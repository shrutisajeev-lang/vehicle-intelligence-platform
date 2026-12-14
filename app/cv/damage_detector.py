"""Visible damage identification.

Primary:  YOLOv8 detector fine-tuned on a car-damage dataset (CarDD: dent, scratch,
          crack, glass_shatter, lamp_broken, tire_flat), served via ONNX.
          Train it with training/train_damage.py (free Colab GPU, ~1h) and place the
          exported file at models/damage_yolov8.onnx.
Fallback: Classical-CV analyser (rust colour segmentation, thin-scratch top-hat
          detection, crack/shatter edge-density analysis) so the pipeline still runs
          end-to-end when no trained weights are present. Its outputs are flagged with
          lower confidence and the record is routed to human review.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from app import config
from app.schemas import BBox, DamageDetection, VehicleDetection

from .yolo_onnx import YoloOnnx

log = logging.getLogger(__name__)

ALWAYS_AT_LEAST_MODERATE = {"glass_shatter", "lamp_broken", "tire_flat", "crack"}


def _location(box, vbox) -> str:
    vx1, vy1, vx2, vy2 = vbox
    cx = ((box[0] + box[2]) / 2 - vx1) / max(vx2 - vx1, 1)
    cy = ((box[1] + box[3]) / 2 - vy1) / max(vy2 - vy1, 1)
    horiz = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
    vert = "upper" if cy < 0.33 else ("lower" if cy > 0.66 else "middle")
    return f"{vert}-{horiz} (image perspective)"


def _severity(dtype: str, area_ratio: float) -> str:
    sev = "minor" if area_ratio < 0.02 else ("moderate" if area_ratio < 0.08 else "severe")
    if dtype in ALWAYS_AT_LEAST_MODERATE and sev == "minor":
        sev = "moderate"
    return sev


class DamageDetector:
    def __init__(self):
        self.model: YoloOnnx | None = None
        if config.DAMAGE_MODEL_PATH.exists():
            self.model = YoloOnnx(config.DAMAGE_MODEL_PATH)
            if not self.model.class_names:
                self.model.class_names = config.DAMAGE_CLASSES
            self.name = f"yolov8-damage-onnx:{config.DAMAGE_MODEL_PATH.name}"
        else:
            self.name = "heuristic-cv-v1 (train damage model for production accuracy)"
        log.info("Damage detector: %s", self.name)

    @property
    def is_learned(self) -> bool:
        return self.model is not None

    def detect(self, img_bgr: np.ndarray, vehicle: VehicleDetection | None,
               occluders: list[list[float]] | None = None) -> list[DamageDetection]:
        h, w = img_bgr.shape[:2]
        vbox = ([vehicle.bbox.x1, vehicle.bbox.y1, vehicle.bbox.x2, vehicle.bbox.y2]
                if vehicle else [0, 0, w, h])
        varea = max((vbox[2] - vbox[0]) * (vbox[3] - vbox[1]), 1)
        if self.model:
            raw = self._detect_learned(img_bgr)
        else:
            masked = img_bgr
            if occluders:  # grey out people standing in front of the vehicle
                masked = img_bgr.copy()
                for ox1, oy1, ox2, oy2 in occluders:
                    masked[int(oy1):int(oy2), int(ox1):int(ox2)] = 128
            raw = self._detect_heuristic(masked, vbox)
            # reject anything covering too much of the vehicle: real damage is local
            raw = [(t, c, b) for t, c, b in raw if (b[2] - b[0]) * (b[3] - b[1]) / varea < 0.12]
        out = []
        for dtype, conf, box in raw:
            # keep damages that overlap the primary vehicle
            ix1, iy1 = max(box[0], vbox[0]), max(box[1], vbox[1])
            ix2, iy2 = min(box[2], vbox[2]), min(box[3], vbox[3])
            inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
            barea = max((box[2] - box[0]) * (box[3] - box[1]), 1)
            if vehicle and inter / barea < 0.3:
                continue
            ar = barea / varea
            out.append(DamageDetection(
                damage_type=dtype, severity=_severity(dtype, ar), confidence=round(conf, 4),
                bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
                location=_location(box, vbox), area_ratio=round(ar, 4)))
        return out

    # ---------- learned model ----------
    def _detect_learned(self, img):
        return [(name, s, b) for _, name, s, b in self.model.predict(img, conf=config.DAMAGE_CONF)]

    # ---------- classical CV fallback ----------
    def _detect_heuristic(self, img, vbox):
        x1, y1, x2, y2 = [int(v) for v in vbox]
        roi = img[y1:y2, x1:x2]
        if roi.size == 0 or min(roi.shape[:2]) < 40:
            return []
        scale = 512 / max(roi.shape[:2])
        small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else roi.copy()
        s = scale if scale < 1 else 1.0
        sh, sw = small.shape[:2]
        found = []

        def to_img(bx, by, bw, bh):
            return [x1 + bx / s, y1 + by / s, x1 + (bx + bw) / s, y1 + (by + bh) / s]

        # 1) Rust / corrosion: orange-brown, moderately saturated pixels
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        rust = cv2.inRange(hsv, (5, 110, 50), (20, 255, 190))
        rust = cv2.morphologyEx(rust, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        rust = cv2.morphologyEx(rust, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(rust)
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            frac = area / (sh * sw)
            if 0.003 < frac < 0.25:
                # rust is texturally noisy; smooth orange paint is not
                patch = cv2.cvtColor(small[by:by + bh, bx:bx + bw], cv2.COLOR_BGR2GRAY)
                if patch.size and patch.std() > 18:
                    found.append(("rust", min(0.35 + frac * 3, 0.6), to_img(bx, by, bw, bh)))

        # 2) Scratches: thin bright/dark streaks via morphological top-hat on the body (lower 3/4)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 7, 40, 7)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        th = cv2.max(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k), cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k))
        _, bw_ = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw_[: sh // 4] = 0  # ignore roof/windows area
        lines = cv2.HoughLinesP(bw_, 1, np.pi / 180, threshold=40, minLineLength=int(0.12 * sw), maxLineGap=4)
        if lines is not None:
            segs = []
            for l in lines.reshape(-1, 4):
                ang = abs(np.degrees(np.arctan2(l[3] - l[1], l[2] - l[0]))) % 180
                # body panel seams/trim are horizontal or vertical; scratches are usually diagonal
                if 12 < ang < 78 or 102 < ang < 168:
                    segs.append(l)
            pts = np.array(segs).reshape(-1, 2) if segs else None
            if 0 < len(segs) <= 8 and pts is not None and \
                    np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]) < 0.08 * sh * sw:
                bx, by = pts.min(0)
                bx2, by2 = pts.max(0)
                found.append(("scratch", min(0.3 + 0.03 * len(segs), 0.5),
                              to_img(bx, by, max(bx2 - bx, 4), max(by2 - by, 4))))

        # 3) Cracks / shattered glass: cells with abnormally dense, multi-directional edges
        edges = cv2.Canny(gray, 60, 160)
        cell = 32
        dens = []
        for cy in range(0, sh - cell + 1, cell):
            for cx in range(0, sw - cell + 1, cell):
                dens.append((edges[cy:cy + cell, cx:cx + cell].mean() / 255, cx, cy))
        if dens:
            vals = np.array([d[0] for d in dens])
            thr = max(vals.mean() + 2.5 * vals.std(), 0.22)
            hot = [(cx, cy) for v, cx, cy in dens if v > thr]
            hx_, hy_ = [c[0] for c in hot], [c[1] for c in hot]
            compact = hot and (max(hx_) - min(hx_) + cell) * (max(hy_) - min(hy_) + cell) <= 6 * len(hot) * cell * cell
            if 2 <= len(hot) <= max(4, len(dens) // 10) and compact:
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
                hx = np.array([c[0] for c in hot]); hy = np.array([c[1] for c in hot])
                bx, by, bx2, by2 = hx.min(), hy.min(), hx.max() + cell, hy.max() + cell
                ang = np.arctan2(gy[by:by2, bx:bx2], gx[by:by2, bx:bx2])[edges[by:by2, bx:bx2] > 0]
                hist, _ = np.histogram(ang, bins=8, range=(-np.pi, np.pi))
                p = hist / max(hist.sum(), 1)
                entropy = -(p[p > 0] * np.log2(p[p > 0])).sum()
                if entropy > 2.7:  # spider-web cracks point in every direction
                    label = "glass_shatter" if by < sh * 0.45 else "crack"
                    found.append((label, 0.4, to_img(bx, by, bx2 - bx, by2 - by)))
        return found

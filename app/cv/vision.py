"""Vision service: image decode -> vehicle detection -> damage detection -> annotation."""
from __future__ import annotations

import base64
import time

import cv2
import numpy as np

from app.schemas import VisionResult

from .damage_detector import DamageDetector
from .vehicle_detector import VehicleDetector

SEV_COLOR = {"minor": (0, 200, 255), "moderate": (0, 140, 255), "severe": (0, 0, 255)}


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Send a JPEG/PNG/WebP file.")
    # cap working resolution for latency
    m = max(img.shape[:2])
    if m > 1600:
        img = cv2.resize(img, None, fx=1600 / m, fy=1600 / m, interpolation=cv2.INTER_AREA)
    return img


class VisionService:
    def __init__(self):
        self.vehicle = VehicleDetector()
        self.damage = DamageDetector()

    def analyze(self, img: np.ndarray) -> VisionResult:
        t0 = time.perf_counter()
        vehicles, people = self.vehicle.detect(img, return_occluders=True)
        primary = self.vehicle.primary(vehicles)
        damages = self.damage.detect(img, primary, occluders=people)
        return VisionResult(
            image_width=img.shape[1], image_height=img.shape[0],
            vehicles=vehicles, primary_vehicle=primary, damages=damages,
            vehicle_model=self.vehicle.name, damage_model=self.damage.name,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1))

    @staticmethod
    def annotate(img: np.ndarray, res: VisionResult, as_base64: bool = True):
        out = img.copy()
        for v in res.vehicles:
            b = v.bbox
            is_primary = res.primary_vehicle is not None and v.bbox == res.primary_vehicle.bbox
            color = (60, 200, 60) if is_primary else (160, 160, 160)
            cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), color, 2, cv2.LINE_AA)
            vt = res.primary_vehicle.vehicle_type if is_primary else v.vehicle_type
            label = f"{vt} {v.confidence:.2f}"
            cv2.putText(out, label, (int(b.x1) + 4, int(b.y1) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        for d in res.damages:
            b = d.bbox
            c = SEV_COLOR[d.severity]
            cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), c, 2, cv2.LINE_AA)
            cv2.putText(out, f"{d.damage_type} ({d.severity})", (int(b.x1), max(int(b.y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
        if not as_base64:
            return out
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

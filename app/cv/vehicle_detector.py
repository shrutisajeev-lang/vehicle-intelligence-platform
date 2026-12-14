"""Vehicle type detection.

Stage 1: YOLOv8 (COCO-pretrained, ONNX) localises vehicles and gives the coarse type
         (car / motorcycle / bus / truck / bicycle).
Stage 2: A body-style estimate (sedan / hatchback / suv / pickup / van ...) from box
         geometry. If you fine-tune a classifier on Stanford Cars / VMMR / the brief's
         dataset, drop it in models/ and wire it in `_sub_type` - the API contract stays
         the same.
"""
from __future__ import annotations

import logging

import numpy as np

from app import config
from app.schemas import BBox, VehicleDetection

from .yolo_onnx import YoloOnnx

log = logging.getLogger(__name__)

# COCO class ids that are vehicles
COCO_VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class VehicleDetector:
    def __init__(self):
        self.model: YoloOnnx | None = None
        self.name = "unavailable"
        if config.VEHICLE_MODEL_PATH.exists():
            self.model = YoloOnnx(config.VEHICLE_MODEL_PATH)
            self.name = f"yolov8-onnx:{config.VEHICLE_MODEL_PATH.name}"
            log.info("Vehicle detector loaded: %s", self.name)
        else:
            log.warning("Vehicle model not found at %s", config.VEHICLE_MODEL_PATH)

    @staticmethod
    def _sub_type(vtype: str, box: list[float], img_shape) -> str | None:
        x1, y1, x2, y2 = box
        w, h = max(x2 - x1, 1), max(y2 - y1, 1)
        ar = w / h
        if vtype == "car":
            # Side views are wide, front/rear views are ~square; only classify confidently-wide views.
            if ar >= 2.6:
                return "sedan"
            if ar >= 2.1:
                return "hatchback"
            if ar >= 1.55:
                return "suv/crossover"
            return "car (front/rear view)"
        if vtype == "truck":
            return "pickup/light-commercial" if ar >= 1.6 else "heavy truck"
        if vtype == "bus":
            return "bus"
        if vtype == "motorcycle":
            return "two-wheeler"
        return None

    def detect(self, img_bgr: np.ndarray, return_occluders: bool = False):
        """Detect vehicles. Optionally also return person boxes (occluders masked out of damage analysis)."""
        if self.model is None:
            return ([], []) if return_occluders else []
        dets = self.model.predict(img_bgr, conf=config.VEHICLE_CONF, classes=set(COCO_VEHICLES) | {0})
        people = [box for cid, _, _, box in dets if cid == 0]
        dets = [d for d in dets if d[0] != 0]
        out = []
        for cid, _, score, box in dets:
            vtype = COCO_VEHICLES[cid]
            out.append(VehicleDetection(
                vehicle_type=vtype,
                sub_type=self._sub_type(vtype, box, img_bgr.shape),
                confidence=round(score, 4),
                bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
            ))
        out = self._merge_overlaps(out)
        return (out, people) if return_occluders else out

    @staticmethod
    def _iou(a: BBox, b: BBox) -> float:
        ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)); iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
        inter = ix * iy
        ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return inter / ua if ua else 0.0

    def _merge_overlaps(self, dets: list[VehicleDetection]) -> list[VehicleDetection]:
        """Same object predicted as two classes (car/truck on pickups & SUVs): keep the most confident box,
        remember the other class so metadata can resolve the ambiguity downstream."""
        dets = sorted(dets, key=lambda d: -d.confidence)
        kept: list[VehicleDetection] = []
        for d in dets:
            for k in kept:
                if self._iou(d.bbox, k.bbox) > 0.6:
                    if d.vehicle_type != k.vehicle_type and d.vehicle_type not in k.alt_types:
                        k.alt_types.append(d.vehicle_type)
                    break
            else:
                kept.append(d)
        return kept

    @staticmethod
    def primary(vehicles: list[VehicleDetection]) -> VehicleDetection | None:
        """Largest, most confident vehicle = the one the customer is talking about."""
        if not vehicles:
            return None
        motor = [v for v in vehicles if v.vehicle_type != "bicycle"]
        vehicles = motor or vehicles

        def score(v: VehicleDetection):
            area = (v.bbox.x2 - v.bbox.x1) * (v.bbox.y2 - v.bbox.y1)
            # customers bring motor vehicles to a service centre; bicycles are usually background
            return area * (0.5 + v.confidence)

        return max(vehicles, key=score)

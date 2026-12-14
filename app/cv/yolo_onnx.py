"""Lightweight YOLOv8 inference on ONNX Runtime (no PyTorch needed at serving time).

Works for any YOLOv8 detection model exported with `yolo export format=onnx`,
whose output has shape (1, 4 + num_classes, N).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class YoloOnnx:
    def __init__(self, model_path: str | Path, class_names: list[str] | None = None):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.imgsz = int(shape[2]) if isinstance(shape[2], int) else 640
        meta = self.session.get_modelmeta().custom_metadata_map
        if class_names is None and "names" in meta:
            # Ultralytics stores names as a python-dict string: {0: 'person', ...}
            import ast
            names = ast.literal_eval(meta["names"])
            class_names = [names[i] for i in sorted(names)]
        self.class_names = class_names or []
        self._lock = threading.Lock()

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (self.imgsz - nh) // 2
        left = (self.imgsz - nw) // 2
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def predict(self, img_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45,
                classes: set[int] | None = None):
        """Return list of (class_id, class_name, confidence, [x1,y1,x2,y2]) in original pixels."""
        canvas, r, left, top = self._letterbox(img_bgr)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        with self._lock:
            out = self.session.run(None, {self.input_name: blob})[0]
        preds = out[0].T  # (N, 4+C)
        boxes_xywh, scores_all = preds[:, :4], preds[:, 4:]
        cls_ids = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls_ids)), cls_ids]
        keep = scores >= conf
        if classes is not None:
            keep &= np.isin(cls_ids, list(classes))
        boxes_xywh, scores, cls_ids = boxes_xywh[keep], scores[keep], cls_ids[keep]
        if len(scores) == 0:
            return []
        xyxy = np.empty_like(boxes_xywh)
        xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / r
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / r
        h, w = img_bgr.shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        # class-aware NMS (offset boxes per class)
        offs = cls_ids[:, None].astype(np.float32) * 4096
        nms_boxes = (xyxy + offs)
        idx = cv2.dnn.NMSBoxes(
            [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in nms_boxes],
            scores.astype(float).tolist(), conf, iou)
        idx = np.array(idx).flatten() if len(idx) else []
        results = []
        for i in idx:
            c = int(cls_ids[i])
            name = self.class_names[c] if c < len(self.class_names) else str(c)
            results.append((c, name, float(scores[i]), [float(v) for v in xyxy[i]]))
        results.sort(key=lambda t: -t[2])
        return results

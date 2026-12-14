"""(Re)create models/yolov8n.onnx - the COCO-pretrained vehicle detector.

  pip install ultralytics
  python training/export_vehicle_model.py            # yolov8n (fast, ~13 MB)
  python training/export_vehicle_model.py yolov8s   # more accurate, ~45 MB

To fine-tune on the brief's vehicle-classification dataset instead, train with
`YOLO('yolov8n.pt').train(data=...)` and export the same way; keep COCO ids or update
COCO_VEHICLES in app/cv/vehicle_detector.py.
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

name = sys.argv[1] if len(sys.argv) > 1 else "yolov8n"
out = Path(YOLO(f"{name}.pt").export(format="onnx", imgsz=640, simplify=True, opset=12))
dst = Path(__file__).resolve().parent.parent / "models" / "yolov8n.onnx"
shutil.copy(out, dst)
print("saved", dst)

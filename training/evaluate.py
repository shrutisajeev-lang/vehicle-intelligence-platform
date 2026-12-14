"""Quick evaluation of vehicle-type detection on a labelled folder.

Folder layout:  eval_dir/<label>/*.jpg   where label in {car, motorcycle, bus, truck, bicycle}
  python training/evaluate.py path/to/eval_dir
Prints accuracy, per-class recall, confusion matrix and mean latency.
"""
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.cv.vehicle_detector import VehicleDetector  # noqa: E402

root = Path(sys.argv[1])
det = VehicleDetector()
conf = defaultdict(Counter)
lat = []
for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    for img_p in cls_dir.glob("*.*"):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        t = time.perf_counter()
        pv = det.primary(det.detect(img))
        lat.append((time.perf_counter() - t) * 1000)
        conf[cls_dir.name][pv.vehicle_type if pv else "none"] += 1
total = sum(sum(c.values()) for c in conf.values())
correct = sum(c[k] for k, c in conf.items())
print(f"Accuracy: {correct}/{total} = {correct / max(total, 1):.3f}   mean latency {sum(lat) / max(len(lat), 1):.1f} ms")
for k, c in conf.items():
    print(f"  {k:12s} recall {c[k] / max(sum(c.values()), 1):.3f}   predictions {dict(c)}")

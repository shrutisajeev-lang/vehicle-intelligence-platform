"""Train the damage detector (YOLOv8) and export it to ONNX for the API.

Recommended: run on Google Colab / Kaggle with a free T4 GPU (~45-90 min).

Datasets (any of these):
  * CarDD (Car Damage Detection, USTC) - 4,000 images, 9,000+ boxes, 6 classes:
    dent, scratch, crack, glass_shatter, lamp_broken, tire_flat. COCO-format -> use --coco-dir.
    https://cardd-ustc.github.io/
  * Roboflow Universe "car damage" datasets - download directly in "YOLOv8" format -> use --data.
  * The dataset shared in the assignment brief (convert to YOLO or COCO format).

Usage
  pip install ultralytics
  # A) dataset already in YOLO format (data.yaml)
  python training/train_damage.py --data /path/to/data.yaml
  # B) CarDD / any COCO-format dataset
  python training/train_damage.py --coco-dir /path/to/CarDD_COCO
       (expects annotations/instances_{train,val}2017.json and {train,val}2017/ image folders)

Output: models/damage_yolov8.onnx  (+ class order printed - set DAMAGE_CLASSES env if it differs)
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def coco_to_yolo(coco_dir: Path, out_dir: Path) -> Path:
    names: list[str] | None = None
    for split in ("train", "val"):
        ann = next((coco_dir / "annotations").glob(f"*{split}*.json"))
        img_dir = next(p for p in coco_dir.iterdir() if p.is_dir() and p.name.startswith(split))
        coco = json.loads(ann.read_text())
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        cat_idx = {c["id"]: i for i, c in enumerate(cats)}
        names = [c["name"].replace(" ", "_") for c in cats]
        imgs = {i["id"]: i for i in coco["images"]}
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        lines: dict[int, list[str]] = {}
        for a in coco["annotations"]:
            im = imgs[a["image_id"]]
            x, y, w, h = a["bbox"]
            W, H = im["width"], im["height"]
            lines.setdefault(a["image_id"], []).append(
                f"{cat_idx[a['category_id']]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        for iid, im in imgs.items():
            src = img_dir / im["file_name"]
            if not src.exists():
                continue
            shutil.copy(src, out_dir / "images" / split / src.name)
            (out_dir / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines.get(iid, [])))
    yaml = out_dir / "data.yaml"
    yaml.write_text(f"path: {out_dir}\ntrain: images/train\nval: images/val\nnames: {names}\n")
    print("Classes:", names)
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="YOLO data.yaml")
    ap.add_argument("--coco-dir", type=Path, help="COCO-format dataset root (e.g. CarDD)")
    ap.add_argument("--model", default="yolov8s.pt", help="yolov8n.pt for speed, yolov8s/m.pt for accuracy")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    from ultralytics import YOLO

    data = args.data or coco_to_yolo(args.coco_dir, ROOT / "training" / "yolo_damage_ds")
    model = YOLO(args.model)
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=15, cos_lr=True, mosaic=1.0, mixup=0.1, degrees=5, fliplr=0.5,
                project=str(ROOT / "training" / "runs"), name="damage")
    metrics = model.val()
    print(f"mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")
    onnx = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=12))
    dst = ROOT / "models" / "damage_yolov8.onnx"
    shutil.copy(onnx, dst)
    print(f"Saved {dst}. Class order: {list(model.names.values())}")
    print("Restart the API - /health will now report the trained damage model.")


if __name__ == "__main__":
    main()

"""
train_cls.py
------------
Task 3 (parking spot crops): train a YOLO *classification* model (free vs busy)
from your existing manifests. No bounding boxes needed.

Step 1: builds data/yolo_cls/{train,val,test}/{free,busy}/ from manifests/*.csv
Step 2: trains yolov8n-cls and evaluates on the test split

Run from the project root:
    python scripts/train_cls.py
    python scripts/train_cls.py --epochs 40 --batch 64 --model yolov8s-cls.pt
    python scripts/train_cls.py --skip-build        # dataset already built
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = {"train": "train.csv", "val": "validation.csv", "test": "test.csv"}


def find_path_column(df):
    for col in df.columns:
        s = df[col].astype(str).str.lower().str.strip()
        if s.str.endswith(IMG_EXT).mean() > 0.9:
            return col
    sys.exit(f"No image-path column found. Columns: {list(df.columns)}")


def resolve(rel, bases):
    rel = rel.replace("\\", "/")
    p = Path(rel)
    if p.is_absolute() and p.exists():
        return p
    for b in bases:
        c = Path(b) / rel
        if c.exists():
            return c
    return None


def build_dataset(manifests, raw, out):
    bases = [Path("."), Path(raw), Path(raw).parent]
    out = Path(out)
    missing = unknown = copied = 0
    for split, csv_name in SPLITS.items():
        df = pd.read_csv(Path(manifests) / csv_name)
        col = find_path_column(df)
        for cls in ("free", "busy"):
            (out / split / cls).mkdir(parents=True, exist_ok=True)
        for rel in df[col].astype(str):
            p = resolve(rel, bases)
            if p is None:
                missing += 1
                continue
            parts = [x.lower() for x in p.parts]
            cls = "busy" if "busy" in parts else "free" if "free" in parts else None
            if cls is None:
                unknown += 1
                continue
            cam = next((x.upper() for x in p.parts if x.upper() in ("A", "B")), "X")
            shutil.copy2(p, out / split / cls / f"{cam}_{p.stem}{p.suffix.lower()}")
            copied += 1
        print(f"[{split}] done")
    print(f"copied={copied} missing={missing} no_free_busy_in_path={unknown}")
    for split in SPLITS:
        for cls in ("free", "busy"):
            n = len(list((out / split / cls).glob("*.*")))
            print(f"  {split:5s} {cls:5s} {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--data", default="data/yolo_cls")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--model", default="yolov8n-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=8)   # early stopping
    ap.add_argument("--name", default="parking_cls_v1")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if not args.skip_build:
        build_dataset(args.manifests, args.raw, args.data)

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        patience=args.patience,
        save_period=5,           # extra checkpoint every 5 epochs (+ best.pt / last.pt)
        device=args.device,
        project="runs",
        name=args.name,
        # augmentation: lighting, small shifts, mirror (two camera angles)
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.3,
        fliplr=0.5, erasing=0.2,
        seed=42,
    )

    best = Path("runs") / args.name / "weights" / "best.pt"
    print(f"\nEvaluating {best} on the TEST split...")
    m = YOLO(str(best)).val(data=args.data, split="test", project="runs", name=f"{args.name}_test")
    print(f"Top-1 accuracy: {m.top1:.4f}")
    print(f"Top-5 accuracy: {m.top5:.4f}  (not meaningful with 2 classes)")
    print("Confusion matrix saved in runs/%s_test/" % args.name)


if __name__ == "__main__":
    main()
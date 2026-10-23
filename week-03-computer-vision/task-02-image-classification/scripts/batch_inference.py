"""Batch inference over a folder of images, saves results to outputs/predictions.csv.
Run: python scripts/batch_inference.py images --model mobilenet --batch-size 8
"""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from classify_image import MODELS, load_model

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default="resnet50", choices=MODELS)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, categories = load_model(args.model, device)
    paths = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in EXTS)
    if not paths:
        raise SystemExit(f"No images found in {args.folder}")

    rows = []
    for start in range(0, len(paths), args.batch_size):
        chunk = paths[start:start + args.batch_size]
        batch = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in chunk]).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(batch), dim=1)
        conf, pred = probs.max(dim=1)
        for p, c, i in zip(chunk, conf, pred):
            label = categories[i] if c >= args.threshold else "uncertain"
            rows.append((p.name, label, f"{c.item():.4f}"))
            print(f"{p.name:24s} {label:24s} {c.item():.2%}")

    with open("outputs/predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "prediction", "confidence"])
        w.writerows(rows)
    print(f"Saved {len(rows)} predictions -> outputs/predictions.csv")


if __name__ == "__main__":
    main()
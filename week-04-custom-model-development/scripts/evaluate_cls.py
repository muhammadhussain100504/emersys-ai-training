"""
evaluate_cls.py
---------------
Detailed evaluation of the trained free/busy classifier.

For the chosen split (default: test) it prints:
  - overall (RAW) accuracy, confusion counts, per-class recall
  - accuracy per camera (A vs B) and per camera x class
  - accuracy PER PARKING SPOT (sorted worst first)
  - optional CLEANED accuracy that excludes spots you list with --exclude-spots
and saves:
  - reports/eval_<split>_predictions.csv   (every image: true, pred, confidence, camera, spot)
  - reports/eval_<split>_per_spot.csv      (accuracy and error counts per spot)
  - reports/errors/<split>/<true>_as_<pred>/  (copies of misclassified images to inspect)

Spot ids look like "B5" or "A1" = camera letter + spot number, parsed from file names
such as B_20150708_1755_32.jpg  ->  spot "B32".

Run from the project root:
    python scripts/evaluate_cls.py
    python scripts/evaluate_cls.py --split val
    python scripts/evaluate_cls.py --split test --exclude-spots B5,B33
    python scripts/evaluate_cls.py --weights runs/parking_cls_v1/weights/best.pt

IMPORTANT: always report RAW accuracy as the headline number. A cleaned number is only
honest if you state which spots were excluded and why (e.g. "car hidden by trees").
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NAME_RE = r"^([AB])_(\d{8})_(\d{4})_(\d+)"


def summarize(df, title):
    print(f"\n===== {title} =====")
    print(f"Images: {len(df)}   Accuracy: {df['correct'].mean():.4f}  ({df['correct'].sum()}/{len(df)})")
    print("Confusion counts (rows=true, cols=predicted):")
    print(pd.crosstab(df["true"], df["pred"]).to_string())
    print("Per-class recall:")
    print(df.groupby("true")["correct"].mean().round(4).to_string())
    print("Accuracy per camera:")
    print(df.groupby("camera")["correct"].agg(["mean", "count"]).round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/train/weights/best.pt")
    ap.add_argument("--data", default="data/yolo_cls")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--exclude-spots", default="",
                    help="comma-separated spot ids to exclude from the CLEANED number, e.g. B5,B33")
    ap.add_argument("--no-copy-errors", action="store_true", help="skip copying misclassified images")
    args = ap.parse_args()

    model = YOLO(args.weights)
    root = Path(args.data) / args.split
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
    print(f"{len(files)} images in {root}")

    rows = []
    for i in range(0, len(files), args.batch):
        chunk = files[i:i + args.batch]
        results = model.predict([str(p) for p in chunk], imgsz=args.imgsz,
                                device=args.device, verbose=False)
        for p, r in zip(chunk, results):
            rows.append(dict(
                path=str(p), true=p.parent.name, pred=r.names[int(r.probs.top1)],
                conf=round(float(r.probs.top1conf), 4),
            ))
        print(f"  {min(i + args.batch, len(files))}/{len(files)}", end="\r")
    print()

    df = pd.DataFrame(rows)
    df["correct"] = df["true"] == df["pred"]
    meta = df["path"].str.replace("\\", "/").str.split("/").str[-1].str.extract(NAME_RE)
    df["camera"] = meta[0].fillna("?")
    df["date"] = meta[1]
    df["time"] = meta[2]
    df["spot"] = (meta[0] + meta[3]).fillna("?")   # e.g. B32

    # ---- RAW results ----
    summarize(df, f"RAW ({args.split})")
    print("Accuracy per camera x class:")
    print(df.groupby(["camera", "true"])["correct"].agg(["mean", "count"]).round(4).to_string())

    # ---- per-spot table ----
    per_spot = (df.groupby("spot")
                  .agg(n=("correct", "size"), errors=("correct", lambda s: int((~s).sum())),
                       accuracy=("correct", "mean"), true_class=("true", lambda s: "/".join(sorted(set(s)))))
                  .sort_values(["errors", "accuracy"], ascending=[False, True]))
    per_spot["accuracy"] = per_spot["accuracy"].round(4)
    per_spot["share_of_all_errors"] = (per_spot["errors"] / max(int((~df["correct"]).sum()), 1)).round(3)
    print("\nPer-spot accuracy (worst first):")
    print(per_spot.to_string())

    # ---- CLEANED results ----
    excl = [s.strip().upper() for s in args.exclude_spots.split(",") if s.strip()]
    if excl:
        unknown = [s for s in excl if s not in set(df["spot"])]
        if unknown:
            print(f"\nWARNING: spots not found in this split: {unknown}")
        clean = df[~df["spot"].isin(excl)]
        summarize(clean, f"CLEANED ({args.split}, excluded: {', '.join(excl)})")
        raw_acc, clean_acc = df["correct"].mean(), clean["correct"].mean()
        print("\n--- SUMMARY (report BOTH numbers and say why spots were excluded) ---")
        print(f"RAW     accuracy: {raw_acc:.4f}   ({len(df)} images)")
        print(f"CLEANED accuracy: {clean_acc:.4f}   ({len(clean)} images, {len(df) - len(clean)} excluded)")

    # ---- save ----
    Path("reports").mkdir(exist_ok=True)
    df.to_csv(f"reports/eval_{args.split}_predictions.csv", index=False)
    per_spot.to_csv(f"reports/eval_{args.split}_per_spot.csv")

    errs = df[~df["correct"]]
    if not args.no_copy_errors:
        for _, row in errs.iterrows():
            d = Path("reports/errors") / args.split / f"{row['true']}_as_{row['pred']}"
            d.mkdir(parents=True, exist_ok=True)
            src = Path(row["path"])
            shutil.copy2(src, d / f"conf{row['conf']:.2f}_{src.name}")
        print(f"\n{len(errs)} misclassified images copied to reports/errors/{args.split}/")
    print(f"Saved: reports/eval_{args.split}_predictions.csv and reports/eval_{args.split}_per_spot.csv")


if __name__ == "__main__":
    main()
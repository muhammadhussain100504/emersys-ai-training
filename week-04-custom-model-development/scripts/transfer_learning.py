"""
transfer_learning.py
--------------------
Task 5 (Transfer learning): compare four ways of training the SAME free/busy classifier
on data/yolo_cls, so you can show the effect of a pretrained backbone, freezing and fine-tuning.

  scratch   : random weights (no pretraining)                     -> baseline, "no transfer"
  frozen    : pretrained backbone FROZEN, only new head trains    -> feature extraction
  finetune  : pretrained, ALL layers trainable                    -> fine-tuning (what train_cls.py did)
  staged    : stage 1 = frozen (train the head), stage 2 = unfreeze everything with a LOWER
              learning rate                                        -> the classic recipe

Concepts (for your README):
  * Pretrained backbone : yolov8n-cls.pt was trained on ImageNet (1000 classes); its early layers
                          already detect edges, textures, shapes, wheels, windows...
  * Replacing the head  : Ultralytics automatically swaps the final 1000-class layer for a
                          2-class layer (free/busy) because your dataset has 2 folders.
  * Freezing            : freeze=9 stops gradient updates for layers 0-8 (the backbone) so only
                          the head (layer 9) learns. Fast, needs little data, can't adapt features.
  * Fine-tuning         : unfreeze all layers, use a small learning rate so pretrained features
                          are adjusted gently instead of destroyed.

v2 fixes:
  * Weights are located via model.trainer.save_dir (Ultralytics may save to
    runs/classify/runs/<name>-2, not runs/<name>, so a hard-coded path crashed).
  * optimizer is set explicitly. With optimizer=auto Ultralytics IGNORES lr0 on short runs and
    picks AdamW with its own lr (~0.0017 here), so --lr0 / --lr-stage2 did nothing.
  * Results are merged into the CSV (one row per mode), so a crash never loses finished modes.
  * --eval-weights lets you score a run that already finished instead of retraining it.

Run from the project root (use a GPU, e.g. Colab T4):
    python scripts/transfer_learning.py --device 0
    python scripts/transfer_learning.py --device 0 --modes frozen,finetune,staged \
        --eval-weights "scratch=/content/project/runs/classify/runs/tl_scratch-2/weights/best.pt@8.0"
        (format: mode=path/to/best.pt@training_minutes ; "@minutes" is optional)
Results table: reports/transfer_learning_results.csv
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

BACKBONE_LAYERS = 9  # yolov8*-cls: layers 0-8 = backbone, layer 9 = classification head
RUNS = Path("runs").resolve()  # absolute, so Ultralytics does not nest it under runs/classify/

AUG = dict(hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=5.0, translate=0.1, scale=0.3,
           fliplr=0.5, erasing=0.2, seed=42)

COLS = ["mode", "val_acc", "test_acc", "minutes", "weights", "note"]


def evaluate(weights, data, imgsz, device):
    m = YOLO(str(weights))
    kw = dict(data=data, imgsz=imgsz, device=device, verbose=False,
              project=str(RUNS), name="tl_eval", exist_ok=True)
    val = m.val(split="val", **kw).top1
    test = m.val(split="test", **kw).top1
    return float(val), float(test)


def train(model, name, args, **kw):
    """Train and return the path of best.pt wherever Ultralytics actually saved it."""
    model.train(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(RUNS), name=name, exist_ok=True, patience=args.patience,
                optimizer=args.optimizer, **AUG, **kw)
    return Path(model.trainer.save_dir) / "weights" / "best.pt"


def load_table(path):
    if path.exists():
        df = pd.read_csv(path)
        return {r["mode"]: r for r in df.to_dict("records")}
    return {}


def save_table(path, table):
    pd.DataFrame(list(table.values()), columns=COLS).to_csv(path, index=False)


def record(table, out, mode, best, note, minutes, args):
    val, test = evaluate(best, args.data, args.imgsz, args.device)
    table[mode] = dict(mode=mode, val_acc=round(val, 4), test_acc=round(test, 4),
                       minutes=minutes, weights=str(best), note=note)
    save_table(out, table)  # save after every mode
    print(f"{mode}: val={val:.4f} test={test:.4f} time={minutes} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo_cls")
    ap.add_argument("--modes", default="scratch,frozen,finetune,staged",
                    help='comma list; use "" to only score --eval-weights')
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--lr0", type=float, default=0.001667,
                    help="default = the lr 'auto' picked in the first scratch run, so runs stay comparable")
    ap.add_argument("--lr-stage2", type=float, default=0.0005, help="lower lr after unfreezing")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--pretrained", default="yolov8n-cls.pt")
    ap.add_argument("--arch", default="yolov8n-cls.yaml", help="same architecture, random weights")
    ap.add_argument("--eval-weights", default="",
                    help='score finished runs without retraining: "mode=path@minutes,mode2=path2"')
    args = ap.parse_args()

    out = Path("reports") / "transfer_learning_results.csv"
    out.parent.mkdir(exist_ok=True)
    table = load_table(out)

    # ---- score runs that already finished ----
    for item in [x.strip() for x in args.eval_weights.split(",") if x.strip()]:
        mode, rest = item.split("=", 1)
        path, _, mins = rest.partition("@")
        print(f"\n########## scoring existing run: {mode} ##########")
        record(table, out, mode.strip(), Path(path.strip()), "existing run (not retrained)",
               float(mins) if mins else None, args)

    # ---- train + score ----
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        t0 = time.time()
        name = f"tl_{mode}"
        print(f"\n########## {mode} ##########")

        if mode == "scratch":
            best = train(YOLO(args.arch), name, args, epochs=args.epochs, lr0=args.lr0, pretrained=False)
            note = "random init, all layers train"
        elif mode == "frozen":
            best = train(YOLO(args.pretrained), name, args, epochs=args.epochs, lr0=args.lr0,
                         freeze=BACKBONE_LAYERS)
            note = f"backbone frozen (layers 0-{BACKBONE_LAYERS - 1}), only head trains"
        elif mode == "finetune":
            best = train(YOLO(args.pretrained), name, args, epochs=args.epochs, lr0=args.lr0)
            note = "pretrained, all layers train"
        elif mode == "staged":
            e1 = max(args.epochs // 3, 2)
            e2 = max(args.epochs - e1, 2)
            s1 = train(YOLO(args.pretrained), name + "_s1", args, epochs=e1, lr0=args.lr0,
                       freeze=BACKBONE_LAYERS)
            best = train(YOLO(str(s1)), name + "_s2", args, epochs=e2, lr0=args.lr_stage2)
            note = f"{e1} ep frozen (lr {args.lr0}) then {e2} ep unfrozen (lr {args.lr_stage2})"
        else:
            print(f"unknown mode {mode}, skipping")
            continue

        record(table, out, mode, best, note, round((time.time() - t0) / 60, 1), args)

    if table:
        print("\n" + pd.DataFrame(list(table.values()), columns=COLS).drop(columns=["weights"]).to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
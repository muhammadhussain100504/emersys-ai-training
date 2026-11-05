"""
metrics_report.py
-----------------
Task 4 (Evaluate custom models): turns reports/eval_<split>_predictions.csv (written by
evaluate_cls.py) into precision / recall / F1, confusion matrix, FP/FN analysis and a
markdown error-analysis report you can paste into the README.

Positive class = "busy" (occupied spot).
  FP (false positive) = free spot predicted busy   -> phantom occupancy, driver skips a free spot
  FN (false negative) = busy spot predicted free   -> missed car, driver is sent to an occupied spot

Run from the project root (after evaluate_cls.py):
    python scripts/metrics_report.py --split test
    python scripts/metrics_report.py --split val
Outputs:
    reports/metrics_<split>.json
    reports/error_analysis_<split>.md
    reports/confusion_matrix_<split>.png   (if matplotlib is installed)

Note: mAP is a metric for OBJECT DETECTION (boxes). A classifier has no boxes, so we use
precision/recall/F1/accuracy instead.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

NAME_RE = r"^([AB])_(\d{8})_(\d{4})_(\d+)"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--positive", default="busy")
    ap.add_argument("--top", type=int, default=8, help="how many most-confident errors to list")
    args = ap.parse_args()

    rep = Path(args.reports)
    df = pd.read_csv(rep / f"eval_{args.split}_predictions.csv")
    name = df["path"].str.replace("\\", "/").str.split("/").str[-1]
    meta = name.str.extract(NAME_RE)
    df["name"] = name
    df["camera"] = meta[0].fillna(df.get("camera", "?"))
    df["spot"] = (meta[0] + meta[3]).fillna("?")
    df["time"] = meta[2]

    pos = args.positive
    neg = [c for c in df["true"].unique() if c != pos][0]
    is_t, is_p = df["true"] == pos, df["pred"] == pos
    tp = int((is_t & is_p).sum()); fn = int((is_t & ~is_p).sum())
    fp = int((~is_t & is_p).sum()); tn = int((~is_t & ~is_p).sum())
    n = len(df)

    p_pos, r_pos, f_pos = prf(tp, fp, fn)           # busy as positive
    p_neg, r_neg, f_neg = prf(tn, fn, fp)           # free as positive
    acc = (tp + tn) / n
    metrics = {
        "split": args.split, "images": n, "accuracy": acc,
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        pos: {"precision": p_pos, "recall": r_pos, "f1": f_pos},
        neg: {"precision": p_neg, "recall": r_neg, "f1": f_neg},
        "macro_f1": (f_pos + f_neg) / 2,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
    }
    (rep / f"metrics_{args.split}.json").write_text(json.dumps(metrics, indent=2))

    # per camera
    cam_rows = []
    for cam, g in df.groupby("camera"):
        t, p = g["true"] == pos, g["pred"] == pos
        ctp, cfn, cfp = int((t & p).sum()), int((t & ~p).sum()), int((~t & p).sum())
        pr, rc, f1 = prf(ctp, cfp, cfn)
        cam_rows.append(dict(camera=cam, n=len(g), accuracy=round((g["true"] == g["pred"]).mean(), 4),
                             precision=round(pr, 4), recall=round(rc, 4), f1=round(f1, 4), FP=cfp, FN=cfn))
    cam = pd.DataFrame(cam_rows)

    # per spot (errors only)
    err = df[df["true"] != df["pred"]].copy()
    spot = (err.groupby(["spot", "true", "pred"]).agg(errors=("name", "size"),
            first=("time", "min"), last=("time", "max")).reset_index()
            .sort_values("errors", ascending=False))
    spot["share_%"] = (100 * spot["errors"] / max(len(err), 1)).round(1)

    # most confident errors
    worst = err.sort_values("conf", ascending=False).head(args.top)[["name", "true", "pred", "conf"]]

    md = []
    md.append(f"# Error analysis ({args.split}, {n} images)\n")
    md.append(f"Positive class: **{pos}**. Overall accuracy **{acc:.2%}**.\n")
    md.append("## Confusion matrix\n")
    md.append(f"| | predicted {pos} | predicted {neg} |\n|---|---|---|\n"
              f"| **true {pos}** | TP = {tp} | FN = {fn} |\n"
              f"| **true {neg}** | FP = {fp} | TN = {tn} |\n")
    md.append("## Precision / recall\n")
    md.append("| class | precision | recall | F1 |\n|---|---|---|---|\n"
              f"| {pos} | {p_pos:.4f} | {r_pos:.4f} | {f_pos:.4f} |\n"
              f"| {neg} | {p_neg:.4f} | {r_neg:.4f} | {f_neg:.4f} |\n"
              f"| macro avg | {(p_pos + p_neg) / 2:.4f} | {(r_pos + r_neg) / 2:.4f} | {(f_pos + f_neg) / 2:.4f} |\n")
    md.append(f"False positive rate (free predicted busy): **{metrics['false_positive_rate']:.2%}** "
              f"| False negative rate (busy predicted free): **{metrics['false_negative_rate']:.2%}**\n")
    md.append("## Per camera\n")
    md.append(cam.to_markdown(index=False) + "\n")
    md.append("## Where the errors are (grouped by spot)\n")
    md.append(spot.head(10).to_markdown(index=False) + "\n")
    md.append("## Most confident errors (likely label noise / occlusion; inspect these images)\n")
    md.append(worst.to_markdown(index=False) + "\n")
    (rep / f"error_analysis_{args.split}.md").write_text("\n".join(md), encoding="utf-8")

    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        cm = np.array([[tp, fn], [fp, tn]])
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], [f"pred {pos}", f"pred {neg}"])
        ax.set_yticks([0, 1], [f"true {pos}", f"true {neg}"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"Confusion matrix ({args.split})")
        fig.tight_layout()
        fig.savefig(rep / f"confusion_matrix_{args.split}.png", dpi=150)
    except Exception as e:  # plotting is optional
        print(f"(skipped confusion matrix plot: {e})")

    print(f"\nSaved: reports/metrics_{args.split}.json, reports/error_analysis_{args.split}.md")


if __name__ == "__main__":
    main()
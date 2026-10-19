"""Compare every evaluated run in one table and one chart.

  python compare_runs.py                      # reads results/*/ (run evaluate.py first)
  python compare_runs.py --results-dir results

Writes results/comparison.md and results/comparison.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()
    root = Path(args.results_dir)

    runs = []
    for mfile in sorted(root.glob("*/metrics.json")):
        d = mfile.parent
        m = json.load(open(mfile))
        a = json.load(open(d / "args.json"))
        h = json.load(open(d / "history.json"))
        runs.append((d.name, m, a, h))
    if not runs:
        raise SystemExit(f"No evaluated runs found in {root}/ (run evaluate.py for each run first).")

    runs.sort(key=lambda r: r[1]["test_acc"], reverse=True)
    head = ("| Run | Model | Optimizer | LR | Augment | Epochs run | Best epoch | Train acc | Val acc | "
            "**Test acc** | Test macro F1 | Params |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = [f"| {n} | {a['model']} | {a['optimizer']} | {a['lr']:g} | {a['augment']} | {m['epochs_run']} | "
            f"{m['best_epoch']} | {m['train_acc_at_best_epoch']:.4f} | {m['val_acc']:.4f} | "
            f"**{m['test_acc']:.4f}** | {m['test_macro_f1']:.4f} | {m['parameters']:,} |"
            for n, m, a, h in runs]
    table = head + "\n" + "\n".join(rows)
    best = runs[0]
    md = (f"# Run comparison\n\n{table}\n\n![Comparison](comparison.png)\n\n"
          f"**Best run by test accuracy:** `{best[0]}` ({best[1]['test_acc']:.4f}).\n\n"
          "Choose the final model using *validation* results and treat the test score as the final report. "
          "Differences below ~0.5% are within run-to-run noise.\n")
    (root / "comparison.md").write_text(md)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for n, m, a, h in runs:
        ep = range(1, len(h["val_acc"]) + 1)
        ax[0].plot(ep, h["val_acc"], label=n); ax[1].plot(ep, h["val_loss"], label=n)
    ax[0].set_title("Validation accuracy"); ax[1].set_title("Validation loss")
    for x in ax:
        x.set_xlabel("epoch"); x.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(root / "comparison.png", dpi=150)

    print(table)
    print(f"\nWrote {root / 'comparison.md'} and {root / 'comparison.png'}")


if __name__ == "__main__":
    main()

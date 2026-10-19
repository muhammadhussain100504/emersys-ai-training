"""Evaluate the best checkpoint on the TEST set and write the performance report.

  python evaluate.py --run-name <run_name>

Produces in results/<run_name>/ :
  metrics.json, classification_report.txt, confusion_matrix.png,
  misclassified.png, REPORT.md
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import get_dataloaders
from engine import evaluate, predict
from models import build_model
from utils import count_params, denormalize, get_device, load_checkpoint, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default=None)
    p.add_argument("--checkpoint", default=None, help="explicit path (overrides --run-name)")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--data-dir", default=None, help="override the data dir stored in the checkpoint")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


def plot_confusion(cm, classes, path):
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * n + 3), max(5, 0.7 * n + 2)))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (row-normalised, counts shown)")
    if n <= 20:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def plot_misclassified(wrong, classes, meta, path):
    if not wrong:
        return False
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (img, true, pred) in zip(axes, wrong):
        im = denormalize(img.unsqueeze(0), meta["mean"], meta["std"])[0]
        ax.imshow(im[0], cmap="gray") if im.shape[0] == 1 else ax.imshow(im.permute(1, 2, 0))
        ax.set_title(f"true: {classes[true]}\npred: {classes[pred]}", fontsize=9, color="crimson")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)
    return True


def top_confusions(cm, classes, k=5):
    pairs = [(int(cm[i, j]), classes[i], classes[j])
             for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    return sorted(pairs, reverse=True)[:k]


def main():
    args = parse_args()
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(args.checkpoint_dir) / args.run_name / "best.pt"
    device = get_device()
    ckpt = load_checkpoint(ckpt_path, device)
    a, meta, classes, history = ckpt["args"], ckpt["meta"], ckpt["classes"], ckpt["history"]
    run_name = args.run_name or ckpt_path.parent.name
    res_dir = Path(args.results_dir) / run_name
    res_dir.mkdir(parents=True, exist_ok=True)

    data = get_dataloaders(a["dataset"], args.data_dir or a["data_dir"], a["model"], a["img_size"],
                           a["batch_size"], args.num_workers, a["augment"], a["val_frac"],
                           a["test_frac"], a["seed"])
    model = build_model(ckpt["model_name"], meta["in_channels"], len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    total, _ = count_params(model)
    criterion = nn.CrossEntropyLoss()

    val_loss, val_acc = evaluate(model, data["loaders"]["val"], criterion, device)
    test_loss, test_acc = evaluate(model, data["loaders"]["test"], criterion, device)
    preds, labels, wrong = predict(model, data["loaders"]["test"], device)

    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    report_txt = classification_report(labels, preds, labels=range(len(classes)),
                                       target_names=classes, zero_division=0)
    report = classification_report(labels, preds, labels=range(len(classes)),
                                   target_names=classes, zero_division=0, output_dict=True)

    best_epoch = ckpt["epoch"]
    epochs_run = len(history["train_loss"])
    tr_acc_at_best = history["train_acc"][best_epoch - 1]

    metrics = {"run_name": run_name, "test_loss": test_loss, "test_acc": float(accuracy_score(labels, preds)),
               "test_macro_f1": float(macro_f1), "val_loss": val_loss, "val_acc": val_acc,
               "train_acc_at_best_epoch": tr_acc_at_best, "best_epoch": best_epoch,
               "epochs_run": epochs_run, "n_test": int(len(labels)), "parameters": total}
    save_json(metrics, res_dir / "metrics.json")
    (res_dir / "classification_report.txt").write_text(report_txt)
    plot_confusion(cm, classes, res_dir / "confusion_matrix.png")
    has_wrong = plot_misclassified(wrong, classes, meta, res_dir / "misclassified.png")

    gap = tr_acc_at_best - val_acc
    if gap > 0.08:
        diag = f"Train accuracy is {gap:.1%} above validation accuracy: clear **overfitting**. More augmentation, dropout, weight decay or more data would help."
    elif gap > 0.03:
        diag = f"Train accuracy is {gap:.1%} above validation accuracy: mild overfitting."
    elif val_acc < 0.8:
        diag = "Train and validation accuracy are close but modest: the model is likely **underfitting**. Try a bigger model, a higher learning rate, more epochs or transfer learning (--model resnet18)."
    else:
        diag = "Train and validation accuracy are close and high: the model generalises well with little overfitting."

    rows = "\n".join(f"| {c} | {report[c]['precision']:.3f} | {report[c]['recall']:.3f} | "
                     f"{report[c]['f1-score']:.3f} | {int(report[c]['support'])} |" for c in classes)
    conf_lines = "\n".join(f"- {n}x: true **{t}** predicted as **{p}**" for n, t, p in top_confusions(cm, classes)) \
        or "- none"

    md = f"""# Performance Report: `{run_name}`

## Setup
| Item | Value |
|---|---|
| Dataset | {a['dataset']} ({len(classes)} classes) |
| Split (train / val / test) | {data['sizes']['train']} / {data['sizes']['val']} / {data['sizes']['test']} |
| Model | {a['model']} ({total:,} parameters, pretrained={a['pretrained'] if a['model'] == 'resnet18' else 'n/a'}) |
| Input | {a['img_size']}x{a['img_size']}, {meta['in_channels']} channel(s) |
| Optimizer / LR / scheduler | {a['optimizer']} / {a['lr']:g} / {a['scheduler']} |
| Batch size | {a['batch_size']} |
| Augmentation | {a['augment']} |
| Epochs run (best epoch) | {epochs_run} of {a['epochs']} max (best: {best_epoch}) |

## Results
| Metric | Value |
|---|---|
| Train accuracy (best epoch) | {tr_acc_at_best:.4f} |
| Validation accuracy | {val_acc:.4f} |
| **Test accuracy** | **{metrics['test_acc']:.4f}** |
| Test macro F1 | {macro_f1:.4f} |
| Test loss | {test_loss:.4f} |

![Training curves](training_curves.png)

## Per-class performance (test set)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{rows}

![Confusion matrix](confusion_matrix.png)

### Most frequent confusions
{conf_lines}

{"![Misclassified examples](misclassified.png)" if has_wrong else ""}

## Analysis (auto-generated)
{diag}

## My observations (fill in)
- What worked / what I changed between runs:
- Which classes are hardest and why (look at the confusion matrix and misclassified images):
- What I would try next:
"""
    (res_dir / "REPORT.md").write_text(md)

    print(report_txt)
    print(f"Test accuracy {metrics['test_acc']:.4f} | macro F1 {macro_f1:.4f} | test loss {test_loss:.4f}")
    print(f"Report written to {res_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()

"""Train a product image classifier.

Examples
--------
  # quick baseline on Fashion-MNIST (auto-download)
  python train.py --dataset fashion_mnist --model simple_cnn --epochs 15

  # your own product images (folder-per-class)
  python train.py --dataset folder --data-dir /content/products --model simple_cnn --img-size 64

  # transfer learning
  python train.py --dataset folder --data-dir /content/products --model resnet18 --img-size 128 --lr 3e-4

  # resume an interrupted run
  python train.py <same args> --run-name my_run --resume checkpoints/my_run/last.pt
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, Adam, AdamW, lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from data import get_dataloaders
from engine import evaluate, train_one_epoch
from models import build_model
from utils import (EarlyStopping, count_params, denormalize, get_device, load_checkpoint,
                   plot_history, save_checkpoint, save_json, set_seed)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--dataset", choices=["fashion_mnist", "folder"], default="fashion_mnist")
    p.add_argument("--data-dir", default="data", help="download dir (fashion_mnist) or image root (folder)")
    p.add_argument("--img-size", type=int, default=None, help="default: 32 (fashion_mnist) / 64 (folder)")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15, help="folder mode only")
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--class-weights", action="store_true", help="weight loss to counter class imbalance")
    # model
    p.add_argument("--model", choices=["simple_cnn", "resnet18"], default="simple_cnn")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--freeze-backbone", action="store_true", help="resnet18: train only the new head")
    # optimisation
    p.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=None, help="default: adamw 1e-2, sgd 5e-4, adam 0")
    p.add_argument("--scheduler", choices=["none", "step", "cosine", "plateau"], default="cosine")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=5, help="early-stopping patience (val loss)")
    # bookkeeping
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", default=None, help="path to a last.pt checkpoint")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--log-dir", default="runs")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_optimizer(name, params, lr, weight_decay):
    if name == "sgd":
        return SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4 if weight_decay is None else weight_decay)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=0.0 if weight_decay is None else weight_decay)
    return AdamW(params, lr=lr, weight_decay=1e-2 if weight_decay is None else weight_decay)


def make_scheduler(name, optimizer, epochs):
    if name == "step":
        return lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.1)
    if name == "cosine":
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "plateau":
        return lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    return None


def main():
    args = parse_args()
    if args.img_size is None:
        args.img_size = 32 if args.dataset == "fashion_mnist" else 64

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    run_name = args.run_name or (
        f"{args.model}_{args.optimizer}_lr{args.lr:g}_bs{args.batch_size}" + ("" if args.augment else "_noaug"))
    ckpt_dir = Path(args.checkpoint_dir) / run_name
    res_dir = Path(args.results_dir) / run_name
    print(f"Run name: {run_name}")

    # ---- 1. data ---------------------------------------------------------------
    data = get_dataloaders(args.dataset, args.data_dir, args.model, args.img_size, args.batch_size,
                           args.num_workers, args.augment, args.val_frac, args.test_frac, args.seed)
    loaders, classes, meta = data["loaders"], data["classes"], data["meta"]
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Split sizes: {data['sizes']}")

    # ---- 2. model, loss, optimiser, scheduler ----------------------------------
    model = build_model(args.model, meta["in_channels"], len(classes),
                        args.pretrained, args.freeze_backbone).to(device)
    total, trainable = count_params(model)
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    weight = None
    if args.class_weights:
        counts = np.bincount(data["train_targets"], minlength=len(classes))
        weight = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=device)
        print("Class weights:", weight.cpu().numpy().round(2))
    criterion = nn.CrossEntropyLoss(weight=weight)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(args.optimizer, params, args.lr, args.weight_decay)
    scheduler = make_scheduler(args.scheduler, optimizer, args.epochs)
    stopper = EarlyStopping(patience=args.patience)

    history = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "lr"]}
    start_epoch = 0

    # ---- 3. optionally resume ---------------------------------------------------
    if args.resume:
        ckpt = load_checkpoint(args.resume, device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler"):
            scheduler.load_state_dict(ckpt["scheduler"])
        stopper.load_state_dict(ckpt["stopper"])
        history = ckpt["history"]
        start_epoch = ckpt["epoch"]
        print(f"Resumed from {args.resume} (completed epochs: {start_epoch})")

    writer = SummaryWriter(Path(args.log_dir) / run_name)
    xb, _ = next(iter(loaders["train"]))  # look at what the model really sees (after augmentation)
    writer.add_images("train_batch_after_augmentation", denormalize(xb[:16], meta["mean"], meta["std"]))

    def payload(epoch):
        return {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "stopper": stopper.state_dict(), "history": history,
                "meta": meta, "classes": classes, "args": vars(args), "model_name": args.model}

    # ---- 4. training loop -------------------------------------------------------
    print("\nStarting training...\n")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, loaders["val"], criterion, device)

        lr_now = optimizer.param_groups[0]["lr"]
        if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
            scheduler.step(va_loss)
        elif scheduler is not None:
            scheduler.step()

        for k, v in zip(history, [tr_loss, va_loss, tr_acc, va_acc, lr_now]):
            history[k].append(float(v))

        improved, stop = stopper.step(va_loss)

        writer.add_scalars("Loss", {"train": tr_loss, "val": va_loss}, epoch + 1)
        writer.add_scalars("Accuracy", {"train": tr_acc, "val": va_acc}, epoch + 1)
        writer.add_scalar("LearningRate", lr_now, epoch + 1)

        save_checkpoint(ckpt_dir / "last.pt", payload(epoch + 1))
        if improved:
            save_checkpoint(ckpt_dir / "best.pt", payload(epoch + 1))

        print(f"epoch {epoch + 1:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | lr {lr_now:.2e} | {time.time() - t0:.1f}s"
              + ("  <- best" if improved else ""))
        if stop:
            print(f"Early stopping: no val-loss improvement for {args.patience} epochs.")
            break

    # ---- 5. wrap up -------------------------------------------------------------
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    best_val_acc = history["val_acc"][best_epoch - 1]
    hparams = {"model": args.model, "optimizer": args.optimizer, "lr": args.lr,
               "batch_size": args.batch_size, "augment": args.augment, "scheduler": args.scheduler}
    writer.add_hparams(hparams, {"hparam/best_val_acc": best_val_acc,
                                 "hparam/best_val_loss": min(history["val_loss"])})
    writer.close()

    plot_history(history, res_dir / "training_curves.png")
    save_json(history, res_dir / "history.json")
    save_json(vars(args), res_dir / "args.json")
    print(f"\nBest epoch: {best_epoch} (val loss {min(history['val_loss']):.4f}, val acc {best_val_acc:.4f})")
    print(f"Best weights : {ckpt_dir / 'best.pt'}")
    print(f"Curves       : {res_dir / 'training_curves.png'}")
    print(f"Next step    : python evaluate.py --run-name {run_name}")


if __name__ == "__main__":
    main()

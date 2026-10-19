"""Small helpers shared by train.py, evaluate.py and infer.py."""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed (works on Colab, servers, CI)
import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make runs repeatable (same split, same init, same shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


class EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0

    def step(self, val_loss: float):
        """Returns (improved, should_stop)."""
        improved = val_loss < self.best - self.min_delta
        if improved:
            self.best = float(val_loss)
            self.counter = 0
        else:
            self.counter += 1
        return improved, self.counter >= self.patience

    def state_dict(self):
        return {"best": self.best, "counter": self.counter}

    def load_state_dict(self, state):
        self.best, self.counter = state["best"], state["counter"]


def save_checkpoint(path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, device="cpu") -> dict:
    # weights_only=True is the safe default: only tensors/primitives are loaded.
    return torch.load(path, map_location=device, weights_only=True)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def denormalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    """Undo Normalize so a batch can be displayed as images. x: (N, C, H, W)."""
    mean = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return (x * std + mean).clamp(0, 1)


def plot_history(history: dict, path) -> None:
    """Training/validation loss + accuracy (+ learning rate) curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    ax[0].plot(epochs, history["train_loss"], label="train")
    ax[0].plot(epochs, history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)

    ax[1].plot(epochs, history["train_acc"], label="train")
    ax[1].plot(epochs, history["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)

    ax[2].plot(epochs, history["lr"])
    ax[2].set_title("Learning rate"); ax[2].set_xlabel("epoch"); ax[2].grid(alpha=.3)

    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)

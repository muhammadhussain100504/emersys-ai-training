"""Data loading: datasets, preprocessing, augmentation, train/val/test splits.

Two dataset modes:
  fashion_mnist : downloads automatically (10 clothing/footwear/bag classes, 28x28 gray).
                  Good for verifying the pipeline quickly.
  folder        : YOUR product images, one sub-folder per class:
                      data_dir/shoes/*.jpg  data_dir/bags/*.jpg ...
                  Split into train/val/test automatically (stratified).
"""
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
FMNIST_STATS = ((0.2860,), (0.3530,))


def default_stats(dataset: str, in_channels: int):
    """Mean/std used by Normalize. Must be identical at train and inference time."""
    if dataset == "fashion_mnist":
        mean, std = FMNIST_STATS
        return mean * in_channels, std * in_channels  # (0.286,)*3 -> 3 values
    return IMAGENET_STATS


def build_transform(meta: dict, train: bool, augment: bool = True):
    """Preprocessing pipeline. `meta` is saved in every checkpoint so inference
    can rebuild exactly the same pipeline."""
    size = meta["img_size"]
    ops = []

    # Match the number of channels the model expects (gray <-> RGB).
    if meta["source_channels"] != meta["in_channels"]:
        ops.append(transforms.Grayscale(num_output_channels=meta["in_channels"]))

    if train and augment:
        ops += [
            transforms.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2 if meta["in_channels"] == 3 else 0.0,
                                   hue=0.02 if meta["in_channels"] == 3 else 0.0),
        ]
    else:
        # Validation / test / inference: deterministic, no randomness.
        ops.append(transforms.Resize((size, size)))

    ops += [transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])]
    return transforms.Compose(ops)


def preprocess_image(path, meta: dict, invert: bool = False, pad_square: bool = False) -> torch.Tensor:
    """Load one image (path or file-like) and return a (1, C, H, W) tensor for the model.

    invert     : flip light/dark. Fashion-MNIST items are light on a BLACK background,
                 so a normal photo on a white background should be inverted.
    pad_square : pad to a square (keeps the aspect ratio) instead of squashing the image.
                 Only use it when the model was trained on square images (e.g. Fashion-MNIST);
                 models trained on a folder dataset were trained with squashing, so keep it off.
    """
    img = Image.open(path).convert("L" if meta["source_channels"] == 1 else "RGB")
    if pad_square and img.width != img.height:
        side = max(img.size)
        canvas = Image.new(img.mode, (side, side), img.getpixel((0, 0)))   # fill with corner colour
        canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
        img = canvas
    if invert:
        img = ImageOps.invert(img)
    return build_transform(meta, train=False)(img).unsqueeze(0)


def get_dataloaders(dataset, data_dir, model_name, img_size, batch_size=64,
                    num_workers=2, augment=True, val_frac=0.15, test_frac=0.15, seed=42):
    source_channels = 1 if dataset == "fashion_mnist" else 3
    in_channels = 3 if model_name == "resnet18" else source_channels
    mean, std = default_stats(dataset, in_channels)
    meta = {"dataset": dataset, "source_channels": source_channels, "in_channels": in_channels,
            "img_size": img_size, "mean": list(mean), "std": list(std)}

    train_tf = build_transform(meta, train=True, augment=augment)
    eval_tf = build_transform(meta, train=False)

    if dataset == "fashion_mnist":
        # Two copies of the same data: one with augmentation, one without, so the
        # validation split is never augmented.
        full_train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=train_tf)
        full_eval = datasets.FashionMNIST(data_dir, train=True, download=True, transform=eval_tf)
        test_ds = datasets.FashionMNIST(data_dir, train=False, download=True, transform=eval_tf)
        targets = np.array(full_train.targets)
        train_idx, val_idx = train_test_split(
            np.arange(len(targets)), test_size=val_frac, stratify=targets, random_state=seed)
        train_ds, val_ds = Subset(full_train, train_idx), Subset(full_eval, val_idx)
        classes = list(full_train.classes)
    elif dataset == "folder":
        full_train = datasets.ImageFolder(data_dir, transform=train_tf)
        full_eval = datasets.ImageFolder(data_dir, transform=eval_tf)
        targets = np.array(full_train.targets)
        idx = np.arange(len(targets))
        trainval_idx, test_idx = train_test_split(
            idx, test_size=test_frac, stratify=targets, random_state=seed)
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=val_frac / (1 - test_frac),
            stratify=targets[trainval_idx], random_state=seed)
        train_ds = Subset(full_train, train_idx)
        val_ds = Subset(full_eval, val_idx)
        test_ds = Subset(full_eval, test_idx)
        classes = list(full_train.classes)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    pin = torch.cuda.is_available()
    common = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, **common),
        "val": DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, **common),
        "test": DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, **common),
    }
    return {"loaders": loaders, "classes": classes, "meta": meta,
            "train_targets": targets[train_idx],
            "sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}}

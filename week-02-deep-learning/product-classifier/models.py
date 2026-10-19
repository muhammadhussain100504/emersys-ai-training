"""Models: a CNN written from scratch, and a pretrained ResNet-18 (transfer learning)."""
import torch.nn as nn
from torchvision import models


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """conv -> batchnorm -> ReLU, twice, then halve the spatial size."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """3 conv blocks (32 -> 64 -> 128 channels) + global average pooling + classifier.

    AdaptiveAvgPool2d(1) squeezes any spatial size down to 1x1, so the network works
    for any input resolution (28, 32, 64, 128...) without recomputing Linear sizes.
    """

    def __init__(self, in_channels: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))  # raw logits


def build_model(name: str, in_channels: int, n_classes: int,
                pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(in_channels, n_classes)

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False          # backbone is frozen
        model.fc = nn.Linear(model.fc.in_features, n_classes)  # new head (trainable)
        return model

    raise ValueError(f"Unknown model: {name}")


# ============================================================
# STEP 1: IMPORTING LIBRARIES
# ============================================================

import os
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# ============================================================
# STEP 2: SETTING HYPERPARAMETERS
# ============================================================

batch_size = 32
epochs = 30
data_augmentation = True
num_classes = 10
subtract_pixel_mean = True

n = 3
version = 1  # 1 = ResNet v1, 2 = ResNet v2

if version == 1:
    depth = n * 6 + 2
elif version == 2:
    depth = n * 9 + 2
else:
    raise ValueError("version must be 1 or 2")

model_type = f"ResNet{depth}_v{version}"

# Development ke liye 2 epochs use kar sakte ho.
# Successful run ke baad epochs = 200 kar dena.

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Model:", model_type)


# ============================================================
# STEP 3: LOADING AND PREPROCESSING CIFAR-10
# ============================================================

# CIFAR-10 ki raw training images load karna.
raw_train = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True
)

# Pixel mean per channel calculate karna.
# Ye TensorFlow ke per-pixel mean subtraction ka
# practical approximation hai.
raw_images = raw_train.data.astype("float32") / 255.0

if subtract_pixel_mean:
    pixel_mean = raw_images.mean(axis=(0, 1, 2))
    pixel_mean = tuple(float(v) for v in pixel_mean)
else:
    pixel_mean = (0.0, 0.0, 0.0)

print("Channel mean:", pixel_mean)

# Training augmentation.
if data_augmentation:
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=pixel_mean,
            std=(1.0, 1.0, 1.0)
        )
    ])
else:
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=pixel_mean,
            std=(1.0, 1.0, 1.0)
        )
    ])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=pixel_mean,
        std=(1.0, 1.0, 1.0)
    )
])

# Same dataset, lekin transforms alag.
train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform
)

# Keras code ki tarah training data aur test data.
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))


# ============================================================
# STEP 4: DEFINING LEARNING RATE
# ============================================================

def lr_schedule(epoch):
    lr = 1e-3

    if epoch > 180:
        lr *= 0.5e-3
    elif epoch > 160:
        lr *= 1e-3
    elif epoch > 120:
        lr *= 1e-2
    elif epoch > 80:
        lr *= 1e-1

    return lr


# ============================================================
# STEP 5: DEFINING A RESNET LAYER FUNCTION
# ============================================================

def resnet_layer(
    in_channels,
    num_filters=16,
    kernel_size=3,
    stride=1,
    activation=True,
    batch_normalization=True
):
    layers = [
        nn.Conv2d(
            in_channels,
            num_filters,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=not batch_normalization
        )
    ]

    if batch_normalization:
        layers.append(nn.BatchNorm2d(num_filters))

    if activation:
        layers.append(nn.ReLU(inplace=True))

    return nn.Sequential(*layers)


# ============================================================
# STEP 6: DEFINING RESNET V1
# ============================================================

class ResidualBlockV1(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = resnet_layer(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride
        )

        self.conv2 = resnet_layer(
            out_channels,
            out_channels,
            kernel_size=3,
            activation=False
        )

        # Dimensions change hon to shortcut ko project karo.
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.conv2(out)

        out = out + identity
        out = self.relu(out)

        return out


class ResNetV1(nn.Module):

    def __init__(self, depth, num_classes=10):
        super().__init__()

        if (depth - 2) % 6 != 0:
            raise ValueError("ResNet v1 depth must be 6n + 2")

        num_blocks = (depth - 2) // 6

        self.in_channels = 16

        self.conv1 = resnet_layer(
            3, 16, kernel_size=3
        )

        self.stage1 = self.make_stage(
            16, num_blocks, stride=1
        )

        self.stage2 = self.make_stage(
            32, num_blocks, stride=2
        )

        self.stage3 = self.make_stage(
            64, num_blocks, stride=2
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64, num_classes)

    def make_stage(self, out_channels, num_blocks, stride):
        blocks = []

        for i in range(num_blocks):
            current_stride = stride if i == 0 else 1

            blocks.append(
                ResidualBlockV1(
                    self.in_channels,
                    out_channels,
                    current_stride
                )
            )

            self.in_channels = out_channels

        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)

        # Softmax yahan apply nahi kar rahe.
        # CrossEntropyLoss logits se khud handle karti hai.
        return x


# ============================================================
# STEP 7: DEFINING RESNET V2
# Pre-activation bottleneck architecture
# ============================================================

class BottleneckV2(nn.Module):

    expansion = 4

    def __init__(self, in_channels, planes, stride=1):
        super().__init__()

        out_channels = planes * self.expansion

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(
            in_channels, planes, kernel_size=1, bias=False
        )

        self.bn2 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn3 = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(
            planes, out_channels, kernel_size=1, bias=False
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        # Pre-activation: BatchNorm + ReLU before convolutions.
        preactivated = self.relu(self.bn1(x))

        if isinstance(self.shortcut, nn.Identity):
            identity = x
        else:
            identity = self.shortcut(preactivated)

        out = self.conv1(preactivated)
        out = self.conv2(self.relu(self.bn2(out)))
        out = self.conv3(self.relu(self.bn3(out)))

        return out + identity


class ResNetV2(nn.Module):

    def __init__(self, depth, num_classes=10):
        super().__init__()

        if (depth - 2) % 9 != 0:
            raise ValueError("ResNet v2 depth must be 9n + 2")

        num_blocks = (depth - 2) // 9

        self.in_channels = 16

        self.conv1 = nn.Conv2d(
            3, 16, kernel_size=3, padding=1, bias=False
        )

        self.stage1 = self.make_stage(16, num_blocks, stride=1)
        self.stage2 = self.make_stage(32, num_blocks, stride=2)
        self.stage3 = self.make_stage(64, num_blocks, stride=2)

        self.bn = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.in_channels, num_classes)

    def make_stage(self, planes, num_blocks, stride):
        blocks = []

        for i in range(num_blocks):
            current_stride = stride if i == 0 else 1

            blocks.append(
                BottleneckV2(
                    self.in_channels,
                    planes,
                    current_stride
                )
            )

            self.in_channels = planes * BottleneckV2.expansion

        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        x = self.relu(self.bn(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)

        return self.fc(x)


# ============================================================
# STEP 8: CREATING AND COMPILING THE MODEL
# ============================================================

if version == 1:
    model = ResNetV1(
        depth=depth,
        num_classes=num_classes
    )
else:
    model = ResNetV2(
        depth=depth,
        num_classes=num_classes
    )

model = model.to(device)

# PyTorch CrossEntropyLoss = log-softmax + NLL loss.
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=lr_schedule(0),
    weight_decay=1e-4
)

print(model)

total_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print("Trainable parameters:", total_params)


# ============================================================
# STEP 9: CHECKPOINTS AND LEARNING RATE SCHEDULING
# ============================================================

save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)

best_accuracy = 0.0

# Original schedule ko har epoch manually apply karenge.
# Is tarah schedule deterministic rahega.
def update_learning_rate(optimizer, epoch):
    lr = lr_schedule(epoch)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    print(f"Learning rate: {lr:.8f}")


# ============================================================
# STEP 10: TRAINING, VALIDATION AND DATA AUGMENTATION
# ============================================================

history = {
    "loss": [],
    "accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # 1. Purane gradients clear.
        optimizer.zero_grad()

        # 2. Forward pass: predictions.
        outputs = model(images)

        # 3. Loss calculate.
        loss = criterion(outputs, labels)

        # 4. Backpropagation.
        loss.backward()

        # 5. Weights update.
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def evaluate(model, loader, criterion):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    # Evaluation mein gradients ki zaroorat nahi.
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


for epoch in range(epochs):

    update_learning_rate(optimizer, epoch)

    train_loss, train_accuracy = train_one_epoch(
        model, train_loader, criterion, optimizer
    )

    val_loss, val_accuracy = evaluate(
        model, test_loader, criterion
    )

    history["loss"].append(train_loss)
    history["accuracy"].append(train_accuracy)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {train_loss:.4f} "
        f"Accuracy: {train_accuracy:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Save best model.
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_accuracy": best_accuracy,
                "depth": depth,
                "version": version
            },
            os.path.join(save_dir, f"{model_type}_best.pth")
        )

        print("Best model saved!")

print("Best validation accuracy:", best_accuracy)


# ============================================================
# PLOTTING TRAINING AND VALIDATION GRAPHS
# ============================================================

plt.figure()
plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"{model_type} - Loss")
plt.legend()
plt.tight_layout()
plt.savefig(f"{model_type}_loss.png")
plt.show()

plt.figure()
plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"{model_type} - Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(f"{model_type}_accuracy.png")
plt.show()

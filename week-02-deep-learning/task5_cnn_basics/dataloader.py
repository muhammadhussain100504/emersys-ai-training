from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from preprocessing import image_transform


def get_dataloaders(batch_size=32):
    # 1. Generate training/validation images
    full_train_dataset = datasets.FakeData(
        size=500,
        image_size=(3, 64, 64),
        num_classes=2,
        transform=image_transform,
        random_offset=0
    )

    # 2. Generate a separate test dataset
    test_dataset = datasets.FakeData(
        size=100,
        image_size=(3, 64, 64),
        num_classes=2,
        transform=image_transform,
        random_offset=1000
    )

    # 3. Split 500 images into 400 train + 100 validation
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [400, 100],
        generator=__import__("torch").Generator().manual_seed(42)
    )

    # 4. Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader

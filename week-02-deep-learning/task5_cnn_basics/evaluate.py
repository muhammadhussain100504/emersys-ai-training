import torch

from dataloader import get_dataloaders
from model import SimpleCNN


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, _, test_loader = get_dataloaders()

    model = SimpleCNN().to(device)

    model.load_state_dict(
        torch.load(
            "cnn_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Correct predictions: {correct}/{total}")


if __name__ == "__main__":
    main()

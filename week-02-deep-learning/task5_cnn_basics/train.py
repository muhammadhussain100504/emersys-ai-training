import torch
import torch.nn as nn
import torch.optim as optim

from dataloader import get_dataloaders
from model import SimpleCNN


def check_accuracy(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    train_loader, val_loader, _ = get_dataloaders()

    model = SimpleCNN().to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 3

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # 1. Forward pass
            outputs = model(images)

            # 2. Calculate loss
            loss = loss_function(outputs, labels)

            # 3. Clear previous gradients
            optimizer.zero_grad()

            # 4. Calculate gradients
            loss.backward()

            # 5. Update model weights
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)
        val_accuracy = check_accuracy(
            model, val_loader, device
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation accuracy: {val_accuracy * 100:.2f}%"
        )

    torch.save(model.state_dict(), "cnn_model.pth")
    print("Model saved successfully!")


if __name__ == "__main__":
    main()

import sys
import torch
from PIL import Image
from torchvision import datasets

from preprocessing import image_transform
from model import SimpleCNN


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SimpleCNN().to(device)

    model.load_state_dict(
        torch.load(
            "cnn_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    if len(sys.argv) > 1:
        # Load your own image
        image = Image.open(sys.argv[1]).convert("RGB")
        image_tensor = image_transform(image)
    else:
        # Generate a sample image without downloading anything
        sample_dataset = datasets.FakeData(
            size=1,
            image_size=(3, 64, 64),
            num_classes=2,
            transform=image_transform,
            random_offset=5000
        )
        image_tensor, _ = sample_dataset[0]

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = probabilities.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()

    print("Predicted class:", predicted_class)
    print(f"Confidence: {confidence * 100:.2f}%")


if __name__ == "__main__":
    main()

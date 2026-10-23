"""Single-image classification with a pretrained model.
Run: python scripts/classify_image.py images/cat.jpg --model resnet50 --topk 5
"""
import argparse
import torch
from PIL import Image
from torchvision import models

MODELS = {
    "resnet50": (models.resnet50, models.ResNet50_Weights),
    "mobilenet": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights),
    "efficientnet": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
    "convnext": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights),
}


def load_model(name, device):
    builder, weights_cls = MODELS[name]
    weights = weights_cls.DEFAULT
    model = builder(weights=weights).eval().to(device)
    return model, weights.transforms(), weights.meta["categories"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="resnet50", choices=MODELS)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, categories = load_model(args.model, device)

    img = Image.open(args.image).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    top = torch.topk(probs, args.topk)
    print(f"Model: {args.model} | device: {device}")
    for p, i in zip(top.values, top.indices):
        print(f"  {categories[i]:28s} {p.item():.2%}")


if __name__ == "__main__":
    main()
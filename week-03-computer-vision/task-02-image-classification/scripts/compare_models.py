"""Compare the four model families on speed and parameters, plus top-1 on one image.
Run: python scripts/compare_models.py images/cat.jpg
"""
import sys
import time

import torch
from PIL import Image
from classify_image import MODELS, load_model

path = sys.argv[1] if len(sys.argv) > 1 else "images/cat.jpg"
device = "cuda" if torch.cuda.is_available() else "cpu"
img = Image.open(path).convert("RGB")

print(f"{'model':14s}{'params(M)':>10s}{'ms/img':>9s}  top-1")
for name in MODELS:
    model, preprocess, categories = load_model(name, device)
    x = preprocess(img).unsqueeze(0).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad():
        model(x)  # warm-up
        t = time.time()
        for _ in range(10):
            out = model(x)
        ms = (time.time() - t) / 10 * 1000
    probs = torch.softmax(out, dim=1)[0]
    c, i = probs.max(0)
    print(f"{name:14s}{params:10.1f}{ms:9.1f}  {categories[i]} ({c.item():.1%})")
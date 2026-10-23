"""Real-time webcam classification. Press q to quit.
Run: python scripts/webcam_classify.py --model mobilenet
"""
import argparse

import cv2
import torch
from PIL import Image
from classify_image import MODELS, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="mobilenet", choices=MODELS)
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess, categories = load_model(args.model, device)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Cannot open camera")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is BGR, model expects RGB
    x = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(0)
    cv2.putText(frame, f"{categories[idx]} {conf.item():.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("classification", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
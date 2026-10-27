"""YOLO detection on a single image.
Run: python scripts/detect_image.py images/street.jpg --model yolo11n.pt --conf 0.25
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--model", default="yolo11n.pt")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.7)
ap.add_argument("--classes", type=int, nargs="*", default=None, help="e.g. 0 2 for person, car")
args = ap.parse_args()

model = YOLO(args.model)
r = model.predict(args.image, conf=args.conf, iou=args.iou, classes=args.classes, verbose=False)[0]

print(f"{len(r.boxes)} detections")
for box in r.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    print(f"  {r.names[int(box.cls[0])]:14s} {float(box.conf[0]):.2f}  ({x1},{y1},{x2},{y2})")

out = Path("outputs") / f"{Path(args.image).stem}_det.jpg"
cv2.imwrite(str(out), r.plot())
print("Saved", out)
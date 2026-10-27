"""Real-time YOLO webcam detection with FPS counter. Press q to quit.
Run: python scripts/detect_webcam.py --model yolo11n.pt --conf 0.4
"""
import argparse
import time

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo11n.pt")
ap.add_argument("--conf", type=float, default=0.4)
ap.add_argument("--source", default=0, help="0 for webcam or a video path")
args = ap.parse_args()

source = int(args.source) if str(args.source).isdigit() else args.source
model = YOLO(args.model)
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    raise SystemExit("Cannot open camera/video")

while True:
    t = time.time()
    ok, frame = cap.read()
    if not ok:
        break
    annotated = model.predict(frame, conf=args.conf, verbose=False)[0].plot()
    fps = 1 / max(time.time() - t, 1e-6)
    cv2.putText(annotated, f"FPS {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("YOLO webcam", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
"""YOLO detection on a video file, saves annotated video.
Run: python scripts/detect_video.py images/traffic.mp4 --model yolo11n.pt
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--model", default="yolo11n.pt")
ap.add_argument("--conf", type=float, default=0.3)
ap.add_argument("--show", action="store_true", help="display window while processing")
args = ap.parse_args()

model = YOLO(args.model)
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    raise SystemExit(f"Cannot open {args.video}")

w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
out_path = Path("outputs") / f"{Path(args.video).stem}_det.mp4"
out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    annotated = model.predict(frame, conf=args.conf, verbose=False)[0].plot()
    out.write(annotated)
    n += 1
    if args.show:
        cv2.imshow("detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Processed {n} frames -> {out_path}")
"""Click on a video frame to define a counting line or a zone polygon.
Prints a YAML snippet with NORMALIZED coordinates, ready to paste into config/default.yaml.

Examples:
    python scripts/select_roi.py --source data/street.mp4 --mode line
    python scripts/select_roi.py --source data/street.mp4 --mode polygon
    python scripts/select_roi.py --source 0 --mode polygon        # webcam

Controls: left click = add point | Enter = finish polygon | r = reset | q / Esc = quit

The frame is shown scaled to fit your screen (default max 1280x720), so you always see the WHOLE
picture, even for 4K video. Coordinates are normalized (0-1), so the scaling does not matter.
Use --frame N to pick a later frame (e.g. one where people are visible).
"""
import argparse

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, help="video path or webcam index")
ap.add_argument("--mode", choices=["line", "polygon"], default="line")
ap.add_argument("--frame", type=int, default=0, help="frame number to use as background (default 0)")
ap.add_argument("--max-width", type=int, default=1280, help="max display width in pixels")
ap.add_argument("--max-height", type=int, default=720, help="max display height in pixels")
args = ap.parse_args()

source = int(args.source) if args.source.isdigit() else args.source
cap = cv2.VideoCapture(source)
if args.frame > 0:
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f"Cannot read a frame from {args.source!r} (frame {args.frame})")

orig_h, orig_w = frame.shape[:2]
scale = min(1.0, args.max_width / orig_w, args.max_height / orig_h)   # never upscale
if scale < 1.0:
    frame = cv2.resize(frame, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
h, w = frame.shape[:2]
print(f"Video frame is {orig_w}x{orig_h}; showing it at {w}x{h} so it fits your screen.")
points: list[tuple[int, int]] = []
done = False


def redraw():
    img = frame.copy()
    for p in points:
        cv2.circle(img, p, 5, (0, 255, 255), -1)
    if len(points) > 1:
        for a, b in zip(points, points[1:]):
            cv2.line(img, a, b, (0, 255, 255), 2)
        if args.mode == "polygon" and len(points) > 2:
            cv2.line(img, points[-1], points[0], (0, 255, 255), 1)
    cv2.imshow("select ROI", img)


def on_mouse(event, x, y, *_):
    global done
    if event == cv2.EVENT_LBUTTONDOWN and not done:
        points.append((x, y))
        if args.mode == "line" and len(points) == 2:
            done = True
        redraw()


cv2.namedWindow("select ROI")
cv2.setMouseCallback("select ROI", on_mouse)
redraw()
while True:
    key = cv2.waitKey(30) & 0xFF
    if key in (ord("q"), 27):
        points.clear()
        break
    if key == ord("r"):
        points.clear()
        done = False
        redraw()
    if (key in (13, 10) and args.mode == "polygon" and len(points) >= 3) or done:
        break
cv2.destroyAllWindows()

if not points:
    raise SystemExit("No points selected.")

norm = [[round(x / w, 3), round(y / h, 3)] for x, y in points]
print("\n# ---- paste into config/default.yaml under analytics ----")
if args.mode == "line":
    print("lines:\n  - name: my_line\n"
          f"    p1: {norm[0]}\n    p2: {norm[1]}\n    classes: [0]")
else:
    print("zones:\n  - name: my_zone\n    restricted: false\n    loiter_seconds: null\n    classes: [0]\n    polygon:")
    for p in norm:
        print(f"      - {p}")

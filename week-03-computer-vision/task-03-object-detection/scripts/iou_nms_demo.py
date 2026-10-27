"""IoU and NMS from scratch (no deep learning). Run: python scripts/iou_nms_demo.py"""
import cv2
import numpy as np


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_thr=0.5):
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) < iou_thr]
    return keep


boxes = [(50, 50, 200, 200), (60, 55, 210, 205), (55, 60, 195, 190), (300, 120, 420, 260)]
scores = [0.90, 0.80, 0.70, 0.85]

print("IoU(box0, box1) =", round(iou(boxes[0], boxes[1]), 3))
print("IoU(box0, box3) =", round(iou(boxes[0], boxes[3]), 3))

keep = nms(boxes, scores, iou_thr=0.5)
print("Kept indices after NMS:", keep)

canvas = np.full((320, 480, 3), 255, np.uint8)
for i, b in enumerate(boxes):
    color = (0, 180, 0) if i in keep else (0, 0, 255)  # green kept, red removed
    cv2.rectangle(canvas, b[:2], b[2:], color, 2)
    cv2.putText(canvas, f"{scores[i]:.2f}", (b[0], b[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
cv2.imwrite("outputs/nms_demo.png", canvas)
print("Saved outputs/nms_demo.png (green = kept, red = suppressed)")
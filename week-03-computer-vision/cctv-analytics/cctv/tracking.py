"""Detection + tracking layer.

The rest of the project only depends on the tiny `Track` dataclass and any object with an
`update(frame) -> list[Track]` method. That keeps the analytics independent from YOLO and
lets tests use a scripted fake tracker instead of a real model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    cls_id: int
    cls_name: str
    conf: float

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom-center of the box = where the object touches the ground ("feet" point).

        Better than the box center for line/zone logic, because it is a point on the floor
        plane and does not move up and down when the object's box size changes.
        """
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class YoloTracker:
    """Ultralytics YOLO detection + built-in multi-object tracking (ByteTrack / BoT-SORT)."""

    def __init__(self, weights: str = "yolo11n.pt", tracker: str = "bytetrack.yaml",
                 conf: float = 0.35, iou: float = 0.5, imgsz: int = 640,
                 device: Optional[str] = None, classes: Optional[Sequence[int]] = None):
        from ultralytics import YOLO  # imported lazily so unit tests don't need it

        self.model = YOLO(weights)
        self.tracker = tracker
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.classes = list(classes) if classes else None

    def update(self, frame) -> list[Track]:
        result = self.model.track(
            frame, persist=True, tracker=self.tracker, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, device=self.device, classes=self.classes, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:  # no confirmed tracks in this frame
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist()
        cls = boxes.cls.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        return [
            Track(track_id=i, bbox=tuple(map(float, b)), cls_id=c,
                  cls_name=result.names[c], conf=float(s))
            for b, i, c, s in zip(xyxy, ids, cls, confs)
        ]


class ScriptedTracker:
    """Fake tracker for tests/demo: `script(frame_idx)` returns the tracks for that frame."""

    def __init__(self, script: Callable[[int], list[Track]]):
        self.script = script
        self._idx = 0

    def update(self, frame) -> list[Track]:
        tracks = self.script(self._idx)
        self._idx += 1
        return tracks

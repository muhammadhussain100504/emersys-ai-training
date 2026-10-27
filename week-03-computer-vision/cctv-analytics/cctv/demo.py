"""Self-contained demo/test scenario: a synthetic video + a scripted fake tracker.

It lets you verify the whole pipeline (counting, zones, alerts, outputs) without a camera,
a video file or a YOLO model. The expected result is known exactly, so tests assert it.

Scenario (640x480, 300 frames @ 30 fps, counting line at y=240, "in" = moving down):
  id1 person walks down through the line            -> line IN
  id2 person walks up through the line              -> line OUT
  id3 car drives down through the line              -> line IN (car)
  id5 person walks down, but beyond the line's end  -> NOT counted
  id6 person walks down the line, then stands in the restricted zone
        -> line IN, zone entry, intrusion alert, loitering alert after 3 s
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Config, parse_config
from .tracking import ScriptedTracker, Track

W, H, FPS, N_FRAMES = 640, 480, 30, 300


@dataclass
class Actor:
    track_id: int
    cls_id: int
    cls_name: str
    f0: int                 # first visible frame
    f1: int                 # frame when it reaches p1 (then it holds position)
    p0: tuple[float, float]  # anchor (bottom-center) at f0
    p1: tuple[float, float]  # anchor at f1
    f_end: int = N_FRAMES - 1
    size: tuple[int, int] = (40, 100)  # box width, height

    def anchor_at(self, f: int):
        if f < self.f0 or f > self.f_end:
            return None
        a = min(1.0, (f - self.f0) / max(1, self.f1 - self.f0))
        return (self.p0[0] + a * (self.p1[0] - self.p0[0]), self.p0[1] + a * (self.p1[1] - self.p0[1]))

    def track_at(self, f: int):
        pos = self.anchor_at(f)
        if pos is None:
            return None
        bw, bh = self.size
        return Track(self.track_id, (pos[0] - bw / 2, pos[1] - bh, pos[0] + bw / 2, pos[1]),
                     self.cls_id, self.cls_name, 0.9)


ACTORS = [
    Actor(1, 0, "person", 0, 150, (160, 100), (160, 400)),
    Actor(2, 0, "person", 30, 180, (320, 400), (320, 100)),
    Actor(3, 2, "car", 60, 250, (480, 60), (480, 440), f_end=250, size=(90, 60)),
    Actor(5, 0, "person", 20, 200, (625, 100), (625, 400), f_end=200),
    Actor(6, 0, "person", 0, 100, (560, 200), (500, 380)),
]

DEMO_CONFIG = {
    "model": {"classes": [0, 2]},
    "analytics": {
        "lost_track_frames": 60,
        "lines": [{"name": "entrance", "p1": [0.05, 0.5], "p2": [0.95, 0.5]}],
        "zones": [{"name": "restricted_area", "restricted": True, "loiter_seconds": 3.0,
                   "classes": [0],
                   "polygon": [[0.55, 0.65], [0.95, 0.65], [0.95, 0.95], [0.55, 0.95]]}],
    },
    "output": {"dir": "outputs/demo", "show": False},
}


def demo_config() -> Config:
    return parse_config(DEMO_CONFIG)


def demo_tracker() -> ScriptedTracker:
    def script(f: int) -> list[Track]:
        return [t for a in ACTORS if (t := a.track_at(f)) is not None]
    return ScriptedTracker(script)


def make_demo_video(path: str | Path) -> Path:
    """Write a simple video: gray background, colored rectangles for each actor."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in range(N_FRAMES):
        img = np.full((H, W, 3), 60, np.uint8)
        for a in ACTORS:
            tr = a.track_at(f)
            if tr is not None:
                x1, y1, x2, y2 = map(int, tr.bbox)
                cv2.rectangle(img, (x1, y1), (x2, y2), (200, 160, 90) if a.cls_id == 0 else (90, 90, 220), -1)
        writer.write(img)
    writer.release()
    return path

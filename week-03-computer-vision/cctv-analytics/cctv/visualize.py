"""All drawing code: boxes, IDs, trails, line, zones, HUD, alert banner."""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np

from .analytics import LineCounter, ZoneMonitor
from .tracking import Track

PALETTE = [(0, 200, 0), (255, 140, 0), (0, 160, 255), (200, 0, 200),
           (0, 220, 220), (255, 80, 80), (120, 120, 255), (180, 180, 0)]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for(cls_id: int):
    return PALETTE[cls_id % len(PALETTE)]


def fit_size(width: int, height: int, max_w: int, max_h: int) -> tuple[int, int]:
    """Largest (w, h) with the same aspect ratio that fits in max_w x max_h (never upscales)."""
    scale = min(1.0, max_w / width, max_h / height)
    return max(1, int(width * scale)), max(1, int(height * scale))


class Drawer:
    def __init__(self, trail_length: int = 30, max_age_frames: int = 60):
        self.trail_length = trail_length
        self.max_age = max_age_frames
        self.s = 1.0  # drawing scale: grows with frame height so text/lines stay readable on 1080p/4K
        self._trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self._seen: dict[int, int] = {}

    def _t(self, n: float) -> int:
        """Scale a line thickness / pixel size."""
        return max(1, int(round(n * self.s)))

    def _update_trails(self, tracks, frame_idx: int) -> None:
        for tr in tracks:
            self._trails[tr.track_id].append((int(tr.anchor[0]), int(tr.anchor[1])))
            self._seen[tr.track_id] = frame_idx
        for tid in [i for i, s in self._seen.items() if frame_idx - s > self.max_age]:
            self._trails.pop(tid, None)
            self._seen.pop(tid, None)

    def draw(self, frame, tracks: list[Track], lines: list[LineCounter], zones: list[ZoneMonitor],
             frame_idx: int, t: float, fps: float, alert_text: str | None = None):
        self.s = max(1.0, frame.shape[0] / 720.0)
        out = frame.copy()
        self._draw_zones(out, zones)
        self._update_trails(tracks, frame_idx)
        self._draw_tracks(out, tracks)
        self._draw_lines(out, lines)
        self._draw_hud(out, lines, zones, t, fps)
        if alert_text:
            self._draw_alert(out, alert_text)
        return out

    def _draw_zones(self, img, zones) -> None:
        overlay = img.copy()
        for z in zones:
            color = (0, 0, 255) if z.restricted else (255, 200, 0)
            cv2.fillPoly(overlay, [np.array(z.polygon, np.int32)], color)
        cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
        for z in zones:
            pts = np.array(z.polygon, np.int32)
            color = (0, 0, 255) if z.restricted else (255, 200, 0)
            cv2.polylines(img, [pts], True, color, self._t(2))
            x, y = pts[0]
            cv2.putText(img, f"{z.name}: {z.occupancy}", (int(x) + 4, int(y) + self._t(20)),
                        FONT, 0.55 * self.s, color, self._t(2))

    def _draw_tracks(self, img, tracks) -> None:
        fs = 0.5 * self.s
        for tr in tracks:
            color = color_for(tr.cls_id)
            trail = self._trails.get(tr.track_id, [])
            for a, b in zip(trail, list(trail)[1:]):
                cv2.line(img, a, b, color, self._t(2))
            x1, y1, x2, y2 = map(int, tr.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, self._t(2))
            label = f"{tr.cls_name} #{tr.track_id} {tr.conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, FONT, fs, self._t(1))
            cv2.rectangle(img, (x1, max(0, y1 - th - self._t(6))), (x1 + tw + self._t(4), y1), color, -1)
            cv2.putText(img, label, (x1 + self._t(2), max(th, y1 - self._t(4))), FONT, fs,
                        (0, 0, 0), self._t(1))
            cv2.circle(img, (int(tr.anchor[0]), int(tr.anchor[1])), self._t(4), (0, 0, 255), -1)

    def _draw_lines(self, img, lines) -> None:
        for ln in lines:
            p1 = (int(ln.p1[0]), int(ln.p1[1]))
            p2 = (int(ln.p2[0]), int(ln.p2[1]))
            cv2.line(img, p1, p2, (0, 255, 255), self._t(3))
            # arrow showing the "in" direction: normal (-dy, dx) (flipped if inverted)
            dx, dy = ln.p2[0] - ln.p1[0], ln.p2[1] - ln.p1[1]
            norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            nx, ny = -dy / norm, dx / norm
            if ln.invert:
                nx, ny = -nx, -ny
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            L = 40 * self.s
            cv2.arrowedLine(img, (mx, my), (int(mx + nx * L), int(my + ny * L)),
                            (0, 255, 255), self._t(2), tipLength=0.4)
            cv2.putText(img, "IN", (int(mx + nx * (L + 8 * self.s)), int(my + ny * (L + 8 * self.s))),
                        FONT, 0.5 * self.s, (0, 255, 255), self._t(2))

    def _draw_hud(self, img, lines, zones, t: float, fps: float) -> None:
        rows = [f"t={t:6.1f}s  FPS={fps:4.1f}"]
        rows += [f"{ln.name}: IN {ln.counts['in']}  OUT {ln.counts['out']}" for ln in lines]
        rows += [f"{z.name}: inside {z.occupancy} (peak {z.peak_occupancy})" for z in zones]
        fs, lh = 0.55 * self.s, self._t(22)
        h = self._t(8) + lh * len(rows)
        w = max(cv2.getTextSize(r, FONT, fs, self._t(1))[0][0] for r in rows) + self._t(16)
        roi = img[0:h, 0:w]
        cv2.addWeighted(np.zeros_like(roi), 0.6, roi, 0.4, 0, roi)
        for i, r in enumerate(rows):
            cv2.putText(img, r, (self._t(8), lh + lh * i - self._t(4)), FONT, fs, (255, 255, 255), self._t(1))

    def _draw_alert(self, img, text: str) -> None:
        h, w = img.shape[:2]
        bh = self._t(40)
        cv2.rectangle(img, (0, h - bh), (w, h), (0, 0, 200), -1)
        cv2.putText(img, f"ALERT: {text}", (self._t(10), h - self._t(12)), FONT, 0.7 * self.s,
                    (255, 255, 255), self._t(2))

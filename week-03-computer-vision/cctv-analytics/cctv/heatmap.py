"""Accumulates where objects spend time and renders a heatmap overlay."""
from __future__ import annotations

import cv2
import numpy as np


class Heatmap:
    def __init__(self, width: int, height: int, scale: int = 4, radius: int = 4):
        self.width, self.height, self.scale, self.radius = width, height, scale, radius
        self.acc = np.zeros((max(1, height // scale), max(1, width // scale)), np.float32)

    def add(self, points) -> None:
        h, w = self.acc.shape
        layer = np.zeros_like(self.acc)
        for x, y in points:
            cx, cy = int(x / self.scale), int(y / self.scale)
            if 0 <= cx < w and 0 <= cy < h:
                cv2.circle(layer, (cx, cy), self.radius, 1.0, -1)
        self.acc += layer

    def render(self, frame, alpha: float = 0.55):
        out = frame.copy()
        if self.acc.max() <= 0:
            return out
        heat = cv2.GaussianBlur(self.acc, (0, 0), sigmaX=3)
        heat = (255.0 * heat / heat.max()).astype(np.uint8)
        heat = cv2.resize(heat, (self.width, self.height))
        color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(frame, 1 - alpha, color, alpha, 0)
        mask = heat > 25
        out[mask] = blended[mask]
        return out

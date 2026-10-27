"""Pure geometry helpers. No OpenCV / ML here, so everything is easy to unit test."""
from __future__ import annotations

import math
from typing import Optional, Sequence

Point = tuple[float, float]


def denormalize(points: Sequence[Sequence[float]], width: int, height: int) -> list[Point]:
    """Convert normalized (0-1) coordinates to pixel coordinates."""
    return [(float(x) * width, float(y) * height) for x, y in points]


def point_in_polygon(pt: Point, polygon: Sequence[Point]) -> bool:
    """Ray-casting test: shoot a ray to the right and count edge crossings (odd = inside)."""
    x, y = pt
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def signed_distance(p: Point, a: Point, b: Point) -> float:
    """Signed perpendicular distance (pixels) from p to the infinite line through a->b.

    Sign convention: positive on the side the normal (-dy, dx) points to.
    Crossing from the negative to the positive side is what we call "in".
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("Line endpoints must be different points")
    return (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / length


def crossing_param(prev_pos: Point, cur_pos: Point, prev_dist: float, cur_dist: float,
                   a: Point, b: Point) -> Optional[float]:
    """Where along segment AB (0 = A, 1 = B) does the move prev_pos -> cur_pos cross the line?

    Returns None if the move is parallel to the line. A result outside [0, 1] means the
    object went around the end of the segment (so it must NOT be counted).
    """
    denom = prev_dist - cur_dist
    if denom == 0:
        return None
    s = prev_dist / denom  # fraction of the way from prev_pos to cur_pos where distance == 0
    x = prev_pos[0] + s * (cur_pos[0] - prev_pos[0])
    y = prev_pos[1] + s * (cur_pos[1] - prev_pos[1])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)

from cctv.tracking import Track


def person(tid: int, x: float, y: float, cls_id: int = 0, name: str = "person") -> Track:
    """A track whose anchor (bottom-center of the box) is exactly (x, y)."""
    return Track(tid, (x - 20, y - 100, x + 20, y), cls_id, name, 0.9)

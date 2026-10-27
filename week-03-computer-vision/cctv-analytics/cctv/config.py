"""YAML configuration -> validated dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ModelCfg:
    weights: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"      # or botsort.yaml
    conf: float = 0.35
    iou: float = 0.5
    imgsz: int = 640
    device: Optional[str] = None         # None = auto, "cpu", or "0" for first GPU
    classes: Optional[list[int]] = None  # COCO ids: 0 person, 2 car, 3 motorcycle, 5 bus, 7 truck


@dataclass
class LineCfg:
    name: str
    p1: list[float]
    p2: list[float]
    classes: Optional[list[int]] = None
    invert: bool = False
    deadband_px: float = 3.0


@dataclass
class ZoneCfg:
    name: str
    polygon: list[list[float]]
    restricted: bool = False
    loiter_seconds: Optional[float] = None
    classes: Optional[list[int]] = None


@dataclass
class AnalyticsCfg:
    lines: list[LineCfg] = field(default_factory=list)
    zones: list[ZoneCfg] = field(default_factory=list)
    lost_track_frames: int = 60
    trail_length: int = 30


@dataclass
class OutputCfg:
    dir: str = "outputs/run"
    save_video: bool = True
    show: bool = False
    heatmap: bool = True
    snapshot_on_alert: bool = True
    display_max_width: int = 1280   # live window is scaled down to fit (saved video keeps full size)
    display_max_height: int = 720


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    analytics: AnalyticsCfg = field(default_factory=AnalyticsCfg)
    output: OutputCfg = field(default_factory=OutputCfg)


def _build(cls, data: dict[str, Any], where: str):
    """Create a dataclass from a dict; unknown keys raise an error (catches typos)."""
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown key(s) {sorted(unknown)} in '{where}'. Allowed: {sorted(allowed)}")
    return cls(**data)


def _check_normalized(points, where: str) -> None:
    for p in points:
        if len(p) != 2 or not all(0.0 <= float(v) <= 1.0 for v in p):
            raise ValueError(f"{where}: point {p} must be [x, y] with values in 0..1 (normalized)")


def parse_config(data: dict[str, Any]) -> Config:
    data = data or {}
    unknown = set(data) - {"model", "analytics", "output"}
    if unknown:
        raise ValueError(f"Unknown top-level key(s): {sorted(unknown)}")

    model = _build(ModelCfg, data.get("model", {}), "model")
    out = _build(OutputCfg, data.get("output", {}), "output")

    a = dict(data.get("analytics", {}))
    lines = [_build(LineCfg, l, f"analytics.lines[{i}]") for i, l in enumerate(a.pop("lines", []))]
    zones = [_build(ZoneCfg, z, f"analytics.zones[{i}]") for i, z in enumerate(a.pop("zones", []))]
    analytics = _build(AnalyticsCfg, a, "analytics")
    analytics.lines, analytics.zones = lines, zones

    for l in lines:
        _check_normalized([l.p1, l.p2], f"line '{l.name}'")
        if l.p1 == l.p2:
            raise ValueError(f"line '{l.name}': p1 and p2 must differ")
    for z in zones:
        if len(z.polygon) < 3:
            raise ValueError(f"zone '{z.name}': polygon needs at least 3 points")
        _check_normalized(z.polygon, f"zone '{z.name}'")
    return Config(model=model, analytics=analytics, output=out)


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        return parse_config(yaml.safe_load(f))

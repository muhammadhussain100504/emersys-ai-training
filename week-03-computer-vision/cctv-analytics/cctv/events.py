"""Event data model and logging (CSV + JSON Lines)."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

ALERT_TYPES = {"intrusion", "loitering"}


@dataclass
class Event:
    t: float          # seconds since start of the video / stream
    frame: int
    type: str         # line_in, line_out, zone_enter, zone_exit, intrusion, loitering
    track_id: int
    cls: str          # class name, e.g. "person"
    source: str       # name of the line or zone that produced the event
    details: dict = field(default_factory=dict)

    @property
    def is_alert(self) -> bool:
        return self.type in ALERT_TYPES

    def to_dict(self) -> dict:
        return {"t": round(self.t, 3), "frame": self.frame, "type": self.type,
                "track_id": self.track_id, "class": self.cls, "source": self.source,
                "details": self.details}


class EventLogger:
    """Appends events to events.csv and events.jsonl as they happen."""

    def __init__(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.events: list[Event] = []
        self._csv_file = open(out_dir / "events.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(["t", "frame", "type", "track_id", "class", "source", "details"])
        self._jsonl = open(out_dir / "events.jsonl", "w", encoding="utf-8")

    def log(self, events: list[Event]) -> None:
        for e in events:
            d = e.to_dict()
            self._csv.writerow([d["t"], d["frame"], d["type"], d["track_id"], d["class"],
                                d["source"], json.dumps(d["details"])])
            self._jsonl.write(json.dumps(d) + "\n")
            self.events.append(e)
        if events:
            self._csv_file.flush()
            self._jsonl.flush()

    def close(self) -> None:
        self._csv_file.close()
        self._jsonl.close()

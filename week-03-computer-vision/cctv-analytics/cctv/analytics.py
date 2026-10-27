"""ROI logic: line crossing counter and zone monitor. Pure Python, no model needed."""
from __future__ import annotations

from collections import defaultdict
from typing import Optional, Sequence

from .events import Event
from .geometry import Point, crossing_param, point_in_polygon, signed_distance
from .tracking import Track


class LineCounter:
    """Counts objects crossing a virtual line segment, with direction.

    "in"  = moving from the negative side to the positive side (see geometry.signed_distance;
            the arrow drawn on the video points in the "in" direction).
    "out" = the opposite direction. Set invert=True to swap.

    Robustness tricks:
      * dead-band: positions within `deadband_px` of the line are ignored, so a person
        jittering on the line is not counted again and again.
      * segment extent: the crossing point must lie between p1 and p2; walking around the
        end of the line does not count.
      * state per track id only; each real crossing is one event.
    """

    def __init__(self, name: str, p1: Point, p2: Point, deadband_px: float = 3.0,
                 invert: bool = False, classes: Optional[Sequence[int]] = None,
                 max_age_frames: int = 90):
        self.name, self.p1, self.p2 = name, p1, p2
        self.deadband_px = deadband_px
        self.invert = invert
        self.classes = set(classes) if classes else None
        self.max_age_frames = max_age_frames
        self.counts = {"in": 0, "out": 0}
        self.by_class: dict[str, dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})
        self._state: dict[int, dict] = {}

    def update(self, tracks: Sequence[Track], frame_idx: int, t: float) -> list[Event]:
        events: list[Event] = []
        for tr in tracks:
            if self.classes is not None and tr.cls_id not in self.classes:
                continue
            pos = tr.anchor
            dist = signed_distance(pos, self.p1, self.p2)
            if self.invert:
                dist = -dist
            st = self._state.get(tr.track_id)
            if st is not None:
                st["seen"] = frame_idx
            if abs(dist) <= self.deadband_px:
                continue  # too close to the line to know which side it is on
            side = 1 if dist > 0 else -1

            if st is None:
                self._state[tr.track_id] = {"side": side, "pos": pos, "dist": dist, "seen": frame_idx}
                continue

            if side != st["side"]:
                param = crossing_param(st["pos"], pos, st["dist"], dist, self.p1, self.p2)
                if param is not None and 0.0 <= param <= 1.0:
                    direction = "in" if st["side"] < 0 else "out"
                    self.counts[direction] += 1
                    self.by_class[tr.cls_name][direction] += 1
                    events.append(Event(t, frame_idx, f"line_{direction}", tr.track_id,
                                        tr.cls_name, self.name,
                                        {"in_total": self.counts["in"], "out_total": self.counts["out"]}))
            st.update(side=side, pos=pos, dist=dist, seen=frame_idx)

        # forget tracks that disappeared long ago (memory + id reuse safety)
        stale = [i for i, s in self._state.items() if frame_idx - s["seen"] > self.max_age_frames]
        for i in stale:
            del self._state[i]
        return events


class ZoneMonitor:
    """Monitors a polygon region: occupancy, entries, dwell time, intrusion and loitering.

    Events: zone_enter, zone_exit, plus intrusion (enter a `restricted` zone) and
    loitering (stay longer than `loiter_seconds`, fired once per visit).
    """

    def __init__(self, name: str, polygon: Sequence[Point], restricted: bool = False,
                 loiter_seconds: Optional[float] = None, classes: Optional[Sequence[int]] = None,
                 exit_frames: int = 5, lost_frames: int = 30):
        self.name, self.polygon = name, list(polygon)
        self.restricted = restricted
        self.loiter_seconds = loiter_seconds
        self.classes = set(classes) if classes else None
        self.exit_frames = exit_frames   # frames outside before we call it an exit (debounce)
        self.lost_frames = lost_frames   # frames unseen before we assume the object left
        self.total_entries = 0
        self.peak_occupancy = 0
        self.alerts = 0
        self.dwell_times: list[float] = []
        self._state: dict[int, dict] = {}

    @property
    def occupancy(self) -> int:
        return len(self._state)

    def update(self, tracks: Sequence[Track], frame_idx: int, t: float) -> list[Event]:
        events: list[Event] = []
        visible = {tr.track_id: tr for tr in tracks
                   if self.classes is None or tr.cls_id in self.classes}

        for tid, tr in visible.items():
            inside = point_in_polygon(tr.anchor, self.polygon)
            st = self._state.get(tid)
            if inside:
                if st is None:
                    self._state[tid] = {"enter_t": t, "cls": tr.cls_name, "outside": 0,
                                        "last_seen": frame_idx, "loitered": False}
                    self.total_entries += 1
                    events.append(Event(t, frame_idx, "zone_enter", tid, tr.cls_name, self.name))
                    if self.restricted:
                        self.alerts += 1
                        events.append(Event(t, frame_idx, "intrusion", tid, tr.cls_name, self.name))
                else:
                    st["outside"] = 0
                    st["last_seen"] = frame_idx
            elif st is not None:
                st["outside"] += 1
                st["last_seen"] = frame_idx

        for tid in list(self._state):
            st = self._state[tid]
            reason = None
            if tid in visible:
                if st["outside"] >= self.exit_frames:
                    reason = "left"
            elif frame_idx - st["last_seen"] > self.lost_frames:
                reason = "lost"
            if reason:
                events.append(self._close(tid, frame_idx, t, reason))

        if self.loiter_seconds is not None:
            for tid, st in self._state.items():
                if not st["loitered"] and t - st["enter_t"] >= self.loiter_seconds:
                    st["loitered"] = True
                    self.alerts += 1
                    events.append(Event(t, frame_idx, "loitering", tid, st["cls"], self.name,
                                        {"dwell_seconds": round(t - st["enter_t"], 2)}))

        self.peak_occupancy = max(self.peak_occupancy, self.occupancy)
        return events

    def finalize(self, frame_idx: int, t: float) -> list[Event]:
        """Close every visit still open at the end of the video so dwell stats are complete."""
        return [self._close(tid, frame_idx, t, "end") for tid in list(self._state)]

    def _close(self, tid: int, frame_idx: int, t: float, reason: str) -> Event:
        st = self._state.pop(tid)
        dwell = max(0.0, t - st["enter_t"])
        self.dwell_times.append(dwell)
        return Event(t, frame_idx, "zone_exit", tid, st["cls"], self.name,
                     {"dwell_seconds": round(dwell, 2), "reason": reason})

    @property
    def avg_dwell(self) -> float:
        return sum(self.dwell_times) / len(self.dwell_times) if self.dwell_times else 0.0

"""The combined real-time pipeline:

    Video -> Detection+Tracking -> ROI logic (lines/zones) -> Counting/Events -> Output
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional, Union

import cv2

from .analytics import LineCounter, ZoneMonitor
from .config import Config
from .events import EventLogger
from .geometry import denormalize
from .heatmap import Heatmap
from .visualize import Drawer, fit_size

Source = Union[int, str]


def is_live(source: Source) -> bool:
    """Webcams and network streams use wall-clock time; files use frame_idx / fps."""
    return isinstance(source, int) or str(source).lower().startswith(("rtsp://", "http://", "https://"))


class Pipeline:
    def __init__(self, cfg: Config, tracker, source: Source, output_dir: Optional[str] = None,
                 show: Optional[bool] = None, save_video: Optional[bool] = None, log_every: int = 0):
        self.cfg = cfg
        self.tracker = tracker
        self.source = source
        self.out_dir = Path(output_dir or cfg.output.dir)
        self.show = cfg.output.show if show is None else show
        self.save_video = cfg.output.save_video if save_video is None else save_video
        self.log_every = log_every  # print tracking info every N frames (0 = off)

    def _build_analytics(self, w: int, h: int):
        a = self.cfg.analytics
        lines = []
        for lc in a.lines:
            p1, p2 = denormalize([lc.p1, lc.p2], w, h)
            lines.append(LineCounter(lc.name, p1, p2, deadband_px=lc.deadband_px, invert=lc.invert,
                                     classes=lc.classes, max_age_frames=a.lost_track_frames))
        zones = [ZoneMonitor(z.name, denormalize(z.polygon, w, h), restricted=z.restricted,
                             loiter_seconds=z.loiter_seconds, classes=z.classes,
                             lost_frames=a.lost_track_frames // 2)
                 for z in a.zones]
        return lines, zones

    def run(self, max_frames: Optional[int] = None) -> dict:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source!r}")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps != src_fps or src_fps > 1000:  # 0, NaN or nonsense
            src_fps = 30.0
        live = is_live(self.source)
        disp_w, disp_h = fit_size(w, h, self.cfg.output.display_max_width, self.cfg.output.display_max_height)
        print(f"Source: {w}x{h} @ {src_fps:.1f} fps | detector input size: {self.cfg.model.imgsz} | "
              f"live window: {disp_w}x{disp_h}")
        window = "CCTV analytics (q to quit)"
        if self.show:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)  # resizable, so it never exceeds the screen
            cv2.resizeWindow(window, disp_w, disp_h)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "alerts").mkdir(exist_ok=True)
        lines, zones = self._build_analytics(w, h)
        logger = EventLogger(self.out_dir)
        drawer = Drawer(self.cfg.analytics.trail_length, self.cfg.analytics.lost_track_frames)
        heatmap = Heatmap(w, h) if self.cfg.output.heatmap else None
        writer = None
        if self.save_video:
            writer = cv2.VideoWriter(str(self.out_dir / "annotated.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

        idx, t, fps_avg = 0, 0.0, 0.0
        start = time.perf_counter()
        last_alert: Optional[tuple[float, str]] = None
        last_frame = None

        try:
            while max_frames is None or idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                tick = time.perf_counter()
                t = (tick - start) if live else idx / src_fps

                tracks = self.tracker.update(frame)

                events = []
                for ln in lines:
                    events += ln.update(tracks, idx, t)
                for z in zones:
                    events += z.update(tracks, idx, t)
                logger.log(events)
                if self.log_every and idx % self.log_every == 0:
                    seen = Counter(tr.cls_name for tr in tracks)
                    print(f"frame {idx:6d} t={t:7.1f}s  tracks={len(tracks)} {dict(seen)}")

                alerts = [e for e in events if e.is_alert]
                if alerts:
                    e = alerts[-1]
                    last_alert = (t, f"{e.type} - {e.cls} #{e.track_id} in '{e.source}'")
                if heatmap is not None:
                    heatmap.add([tr.anchor for tr in tracks])

                banner = last_alert[1] if last_alert and t - last_alert[0] < 2.0 else None
                annotated = drawer.draw(frame, tracks, lines, zones, idx, t, fps_avg, banner)
                last_frame = frame

                if alerts and self.cfg.output.snapshot_on_alert:
                    for e in alerts:
                        cv2.imwrite(str(self.out_dir / "alerts" /
                                        f"alert_f{idx:06d}_{e.type}_id{e.track_id}.jpg"), annotated)
                if writer is not None:
                    writer.write(annotated)
                if self.show:
                    shown = annotated if (disp_w, disp_h) == (w, h) else cv2.resize(
                        annotated, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
                    cv2.imshow(window, shown)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                inst = 1.0 / max(time.perf_counter() - tick, 1e-6)
                fps_avg = inst if idx == 0 else 0.9 * fps_avg + 0.1 * inst
                idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if self.show:
                cv2.destroyAllWindows()

        for z in zones:  # close open visits so dwell statistics are complete
            logger.log(z.finalize(idx, t))
        if heatmap is not None and last_frame is not None:
            cv2.imwrite(str(self.out_dir / "heatmap.png"), heatmap.render(last_frame))
        logger.close()

        elapsed = time.perf_counter() - start
        summary = {
            "source": str(self.source),
            "frames_processed": idx,
            "video_seconds": round(t, 2),
            "processing_seconds": round(elapsed, 2),
            "avg_processing_fps": round(idx / elapsed, 2) if elapsed > 0 else 0.0,
            "lines": {ln.name: {"in": ln.counts["in"], "out": ln.counts["out"],
                                "by_class": {k: dict(v) for k, v in ln.by_class.items()}}
                      for ln in lines},
            "zones": {z.name: {"total_entries": z.total_entries, "peak_occupancy": z.peak_occupancy,
                               "avg_dwell_seconds": round(z.avg_dwell, 2), "alerts": z.alerts}
                      for z in zones},
            "event_counts": dict(Counter(e.type for e in logger.events)),
        }
        with open(self.out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary

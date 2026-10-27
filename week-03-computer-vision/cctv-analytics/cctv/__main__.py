"""Command line entry point:  python -m cctv --source video.mp4 --config config/default.yaml"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .pipeline import Pipeline


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m cctv", description="CCTV analytics pipeline")
    ap.add_argument("--source", help="video file, webcam index (e.g. 0) or rtsp:// URL")
    ap.add_argument("--config", default="config/default.yaml", help="YAML config file")
    ap.add_argument("--output", help="output directory (overrides config)")
    ap.add_argument("--weights", help="YOLO weights (overrides config), e.g. yolo11s.pt")
    ap.add_argument("--tracker", help="bytetrack.yaml or botsort.yaml (overrides config)")
    ap.add_argument("--conf", type=float, help="detection confidence threshold (overrides config)")
    ap.add_argument("--imgsz", type=int, help="detector input size, e.g. 960 or 1280 for small/far objects")
    ap.add_argument("--verbose", action="store_true", help="print tracking info every 30 frames")
    ap.add_argument("--device", help="cpu, 0 (first GPU), ... (overrides config)")
    ap.add_argument("--show", action="store_true", help="show live window (press q to quit)")
    ap.add_argument("--no-video", action="store_true", help="do not write annotated.mp4")
    ap.add_argument("--max-frames", type=int, help="stop after N frames (quick tests)")
    ap.add_argument("--demo", action="store_true",
                    help="run the built-in synthetic scenario (no model, no video needed)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.demo:
        from .demo import demo_config, demo_tracker, make_demo_video
        cfg = demo_config()
        out = Path(args.output or cfg.output.dir)
        video = make_demo_video(out / "demo_input.mp4")
        pipe = Pipeline(cfg, demo_tracker(), str(video), output_dir=str(out),
                        show=args.show, save_video=not args.no_video)
    else:
        if args.source is None:
            print("error: --source is required (or use --demo)", file=sys.stderr)
            return 2
        cfg = load_config(args.config)
        m = cfg.model
        from .tracking import YoloTracker
        tracker = YoloTracker(weights=args.weights or m.weights, tracker=args.tracker or m.tracker,
                              conf=args.conf if args.conf is not None else m.conf, iou=m.iou,
                              imgsz=args.imgsz or m.imgsz, device=args.device or m.device, classes=m.classes)
        cfg.model.imgsz = args.imgsz or m.imgsz
        source = int(args.source) if args.source.isdigit() else args.source
        pipe = Pipeline(cfg, tracker, source, output_dir=args.output,
                        show=True if args.show else None, save_video=False if args.no_video else None,
                        log_every=30 if args.verbose else 0)

    summary = pipe.run(max_frames=args.max_frames)
    print(json.dumps(summary, indent=2))
    print(f"\nResults saved in: {pipe.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# CCTV Analytics — Week 3 Deliverable

A real-time computer-vision pipeline that turns CCTV video into **counts, alerts and events**:

```
Video ─▶ Detection (YOLO) ─▶ Tracking (ByteTrack/BoT-SORT) ─▶ ROI logic ─▶ Counting / Events ─▶ Output
```

It counts people/vehicles crossing a line (with direction), monitors zones (occupancy, dwell time),
raises **intrusion** and **loitering** alerts, and writes an annotated video, event logs, alert
snapshots, a movement heatmap and a JSON summary.

![demo alert frame](docs/demo_alert.jpg)

*(Frame from the built-in synthetic demo: counting line with IN arrow, restricted zone, track IDs + trails, HUD, alert banner.)*

---

## 1. Features

| Feature | Details |
|---|---|
| Detection | Pretrained YOLO (Ultralytics, COCO classes: person, car, motorcycle, bus, truck, ...) |
| Tracking | Built-in ByteTrack (default) or BoT-SORT, persistent track IDs |
| Line crossing | Direction-aware IN/OUT counts, per class, jitter-proof (dead-band), segment-extent aware |
| Zone monitoring | Occupancy, peak occupancy, entries, dwell time, border-jitter debounce |
| Alerts | `intrusion` (enter restricted zone), `loitering` (stay too long), snapshot saved per alert |
| Outputs | `annotated.mp4`, `events.csv`, `events.jsonl`, `summary.json`, `heatmap.png`, `alerts/*.jpg` |
| Sources | Video file, webcam index, RTSP/HTTP stream |
| Config | One YAML file, resolution-independent (normalized coordinates) |
| Tooling | Click-to-define ROI helper, built-in no-model demo, 41 automated tests |

---

## 2. Project structure

```
cctv-analytics/
├── README.md
├── requirements.txt
├── pytest.ini
├── config/
│   └── default.yaml          # model, lines, zones, output settings
├── cctv/                     # the Python package
│   ├── __main__.py           # CLI:  python -m cctv ...
│   ├── config.py             # YAML -> validated dataclasses
│   ├── geometry.py           # point-in-polygon, signed distance, crossing math (pure)
│   ├── tracking.py           # Track dataclass, YoloTracker (YOLO+tracker), ScriptedTracker (tests)
│   ├── analytics.py          # LineCounter and ZoneMonitor (the "vision logic")
│   ├── events.py             # Event dataclass + CSV/JSONL logger
│   ├── heatmap.py            # movement heatmap accumulation/rendering
│   ├── visualize.py          # drawing: boxes, IDs, trails, line, zones, HUD, alert banner
│   ├── pipeline.py           # the main loop that connects everything
│   └── demo.py               # synthetic video + scripted scenario (for demo and tests)
├── scripts/
│   └── select_roi.py         # click on a frame -> YAML coordinates
├── tests/                    # pytest suite (unit + end-to-end)
├── data/                     # put your input videos here (git-ignored)
├── outputs/                  # results are written here (git-ignored)
└── docs/                     # images used in this README
```

---

## 3. How it is built (design walkthrough)

### 3.1 Data flow, one frame at a time
`pipeline.py` runs this loop for every frame:

1. **Read** the frame (`cv2.VideoCapture`) and compute the timestamp `t`
   (`frame_idx / fps` for files so results are reproducible; wall-clock for webcam/RTSP).
2. **Detect + track**: `tracker.update(frame)` returns a list of `Track(track_id, bbox, class, conf)`.
3. **ROI logic**: every `LineCounter` and `ZoneMonitor` receives the tracks and returns `Event`s.
4. **Log** events to CSV/JSONL, update the heatmap, remember the latest alert.
5. **Draw** the overlay (`visualize.Drawer`), save alert snapshots, write/show the frame.
6. At the end: close open zone visits, save `heatmap.png` and `summary.json`.

### 3.2 Why the code is split this way
- **`Track` is the only thing the analytics know about.** `analytics.py` has no YOLO, no OpenCV
  and no video, so it is tested with hand-made tracks (milliseconds, deterministic).
- **`tracking.py` hides YOLO behind `update(frame) -> list[Track]`.** Anything with that method
  works, so tests and the demo use `ScriptedTracker` and the real run uses `YoloTracker`.
  Swapping to another detector later only touches this file.
- **`geometry.py` is pure math**, separated so the trickiest logic (line crossing) is provable.
- **Config is validated** (`config.py`): unknown keys or non-normalized coordinates raise a clear
  error instead of silently doing nothing.

### 3.3 Detection and tracking
`YoloTracker` calls `model.track(frame, persist=True, tracker="bytetrack.yaml", ...)`.
- **Detection** gives boxes + class + confidence per frame (Task 3 of this week).
- **Tracking-by-detection** links boxes across frames and assigns a stable **track ID** (Task 5).
  ByteTrack also uses low-confidence boxes to keep tracks alive through partial occlusion;
  BoT-SORT adds camera-motion compensation and optional re-ID (slower).
- IDs are what makes *counting* possible: without them you would count the same person in every frame.
- Only classes in `model.classes` are detected (default: person, car, motorcycle, bus, truck).

### 3.4 The anchor point
All line/zone tests use the **bottom-center of the box** (`Track.anchor`), i.e. where the
object touches the ground, not the box center. It is a point on the floor plane and does not
shift when the box height changes (crouching, partial occlusion).

### 3.5 Line crossing (`LineCounter`)
For a line A→B, `geometry.signed_distance(p, A, B)` tells which side of the line a point is on
(sign) and how far (pixels). A crossing is a **sign change between two frames of the same
track ID**. Direction: moving from negative to positive side = **IN**, otherwise **OUT**
(the yellow arrow on the video points to the IN side; `invert: true` swaps it).

Robustness built in:
- **Dead-band** (`deadband_px`): positions within a few pixels of the line are ignored, so
  someone hovering on the line does not produce a flood of counts.
- **Segment extent**: the crossing point must lie *between* A and B (`crossing_param` in 0..1).
  Walking around the end of a short line is not counted.
- **Started past the line** is not counted (we never saw it cross).
- **Pruning**: state of tracks unseen for `lost_track_frames` is dropped.

### 3.6 Zones (`ZoneMonitor`)
A zone is a polygon (`point_in_polygon`, ray casting; works for concave shapes). Per track:
- **enter** when the anchor first falls inside → `zone_enter` (+ `intrusion` if `restricted`)
- **exit** when outside for `exit_frames` consecutive frames (debounce against border jitter) or
  when the track is lost for too long, or at the end of the video → `zone_exit` with `dwell_seconds`
- **loitering** once per visit when dwell ≥ `loiter_seconds`
- Tracks `occupancy`, `peak_occupancy`, `total_entries`, `avg_dwell`.

### 3.7 Events and outputs
Every notable thing is an `Event(t, frame, type, track_id, class, source, details)` written
immediately (and flushed) to `events.csv` / `events.jsonl`, so a crash does not lose history.
`summary.json` aggregates totals; alerts also save an annotated snapshot.

---

## 4. Installation

Requirements: Python 3.9+ (3.10+ recommended). A GPU is optional; `yolo11n` runs on CPU.

```bash
cd cctv-analytics
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
YOLO weights (`yolo11n.pt`) download automatically the first time you run with a real video
(internet needed once). On a machine with NVIDIA GPU, install the CUDA build of PyTorch first
(see pytorch.org) and pass `--device 0`.

---

## 5. How to run

### 5.1 Verify everything works (no camera, no model, no video needed)
```bash
python -m cctv --demo
```
Creates a synthetic scene and runs the *real* pipeline on it. Expected result in
`outputs/demo/summary.json`: `entrance` IN **3**, OUT **1** (persons 2/1, car 1/0), zone
`restricted_area`: 1 entry, 2 alerts (1 intrusion + 1 loitering).

### 5.2 Run the tests
```bash
pytest -q
```
Expected: `41 passed` (+1 skipped if ultralytics/weights are unavailable; see section 9).

### 5.3 Analyze your own video
1. Put a video in `data/` (any street / entrance / corridor CCTV-style clip; a fixed camera works best).
2. Define the line and zone by clicking on the first frame:
   ```bash
   python scripts/select_roi.py --source data/street.mp4 --mode line --frame 120
   python scripts/select_roi.py --source data/street.mp4 --mode polygon --frame 120
   ```
   The frame is scaled to fit your screen (even for 4K video); `--frame 120` uses a later frame where
   people are visible. Paste the printed YAML into `config/default.yaml` (replace the example `lines` / `zones`).
3. Run:
   ```bash
   python -m cctv --source data/street.mp4 --config config/default.yaml --output outputs/street_run
   ```
   Add `--show` for a live window (`q` quits), `--no-video` to skip writing the mp4,
   `--max-frames 300` for a quick trial.

### 5.4 Webcam / live stream
```bash
python -m cctv --source 0 --show                          # webcam
python -m cctv --source rtsp://user:pass@ip:554/stream    # IP camera
```

### 5.5 Useful options
| Option | Meaning |
|---|---|
| `--weights yolo11s.pt` | bigger, more accurate model |
| `--tracker botsort.yaml` | use BoT-SORT instead of ByteTrack |
| `--conf 0.5` | stricter detection threshold |
| `--imgsz 960` | detector input size; larger finds small/far people (slower) |
| `--verbose` | print tracks per class every 30 frames (to see whether detection works) |
| `--device cpu` / `--device 0` | force CPU / first GPU |
| `--output DIR` | where to write results |

---

## 6. Configuration reference (`config/default.yaml`)

All coordinates are **normalized** `[x, y]` in 0–1 (fraction of width/height), so the same config works at any resolution.

```yaml
model:
  weights: yolo11n.pt      # yolo11n / s / m ...
  tracker: bytetrack.yaml  # or botsort.yaml
  conf: 0.35               # detection threshold
  iou: 0.5                 # NMS threshold
  imgsz: 640
  device: null             # null auto | cpu | "0"
  classes: [0, 2, 3, 5, 7] # COCO ids

analytics:
  lost_track_frames: 60
  trail_length: 30
  lines:
    - {name: entrance, p1: [0.1, 0.6], p2: [0.9, 0.6], classes: [0], invert: false, deadband_px: 3.0}
  zones:
    - name: restricted_area
      restricted: true
      loiter_seconds: 10
      classes: [0]
      polygon: [[0.6, 0.2], [0.95, 0.2], [0.95, 0.55], [0.6, 0.55]]

output:
  dir: outputs/run
  save_video: true
  show: false
  heatmap: true
  snapshot_on_alert: true
```
You can define several lines and zones. `classes` on a line/zone filters which classes it applies to.

---

## 7. Outputs

| File | Content |
|---|---|
| `annotated.mp4` | Video with boxes, IDs, trails, line, zones, HUD counters, alert banner |
| `events.csv` / `events.jsonl` | One row per event (chronological) |
| `summary.json` | Totals per line/zone, event counts, processing speed |
| `heatmap.png` | Where objects spent time (last frame + heat overlay) |
| `alerts/` | Snapshot image for each intrusion/loitering alert |

**Event types**

| `type` | When | `details` |
|---|---|---|
| `line_in` / `line_out` | an object crosses a line | running totals |
| `zone_enter` | anchor point enters a zone | – |
| `zone_exit` | left / lost / video ended | `dwell_seconds`, `reason` |
| `intrusion` | entered a `restricted` zone | – (alert) |
| `loitering` | dwell ≥ `loiter_seconds` | `dwell_seconds` (alert) |

Example `summary.json` (from the demo):
```json
{
  "frames_processed": 300,
  "lines": {"entrance": {"in": 3, "out": 1, "by_class": {"person": {"in": 2, "out": 1}, "car": {"in": 1, "out": 0}}}},
  "zones": {"restricted_area": {"total_entries": 1, "peak_occupancy": 1, "avg_dwell_seconds": 7.87, "alerts": 2}},
  "event_counts": {"line_in": 3, "line_out": 1, "zone_enter": 1, "intrusion": 1, "loitering": 1, "zone_exit": 1}
}
```

---

## 8. Tuning guide

| Problem | Try |
|---|---|
| Missed detections | lower `conf` (0.25), larger model (`yolo11s/m`), higher `imgsz` (960) |
| False detections | raise `conf` (0.5), restrict `classes` |
| Same person gets new IDs (double counts) | `botsort.yaml`, keep camera angle fixed, increase `lost_track_frames` |
| Slow / low FPS | `yolo11n`, lower `imgsz` (480), GPU (`--device 0`), `--no-video` |
| Counts on wrong direction | `invert: true` on the line |
| Line counts jitter | increase `deadband_px` (5–8) |
| Zone flickers enter/exit | raise `exit_frames` in `ZoneMonitor` (default 5) |
| Place the line | across the walking path, where people are fully visible and not too crowded |

---

## 9. Testing

`pytest -q` runs 41 tests (+1 optional):

| File | What it verifies |
|---|---|
| `test_geometry.py` | point-in-polygon (incl. concave), signed distance, crossing math |
| `test_line_counter.py` | in/out, jitter, in-then-out, around-the-end, invert, class filter, pruning |
| `test_zone_monitor.py` | enter/exit/dwell, border jitter, intrusion, loitering once, lost tracks, peak occupancy |
| `test_config.py` | default config valid, typo keys rejected, non-normalized coords rejected |
| `test_yolo_adapter.py` | YOLO result → `Track` conversion with a fake model (no weights needed) |
| `test_pipeline_demo.py` | **end to end**: synthetic video → real pipeline → exact counts, alerts, output files, frame count |
| `test_yolo_smoke.py` | *(optional)* real YOLO on a sample image; auto-skipped without ultralytics/weights |

**What was and was not verified while building this project:** all analytics, config, pipeline,
output files and the YOLO result-conversion logic are covered by the tests above and pass.
The *real* model path (`YoloTracker` with actual weights) could not be executed in the build
environment (no space for PyTorch), so run `pytest -q tests/test_yolo_smoke.py` once on your
machine, and then try a real video. If anything fails there, it will be in `tracking.py` only.

---

## 10. Known limitations

- Needs a **fixed camera**; moving cameras break line/zone positions (and ID stability).
- Heavy occlusion or crowds can swap/lose IDs, so counts are estimates, not ground truth.
- Anchor-point logic assumes roughly ground-level, overhead-ish views; extreme perspectives need care.
- Pretrained COCO models only know 80 classes and are not tuned for your camera.
- Time uses video time for files and wall-clock for live streams.
- Single camera, no database, no web dashboard (see ideas below).

## 11. Ideas for extension

- FastAPI service exposing live counts and events, plus a small dashboard
- Per-hour/day aggregation and charts from `events.csv`
- Queue monitoring (zone occupancy + dwell thresholds) and speed estimation
- Fine-tune YOLO on your own camera data; add class-specific lines
- Email/Telegram/webhook notifications on alerts
- Multi-camera support (one pipeline per source)

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot open video source` | wrong path/index; try an absolute path; for webcams try `--source 1` |
| `ModuleNotFoundError: ultralytics` | `pip install -r requirements.txt` in the active venv |
| Weights fail to download | check internet; or download `yolo11n.pt` manually into the project folder |
| Window shows only a zoomed corner of the video | The video is larger than your screen (e.g. 4K). Fixed: windows now scale to fit (`output.display_max_width/height` in the config). The saved `annotated.mp4` keeps the full resolution |
| IN/OUT stay 0 and no boxes | The default line/zone are only examples: define yours with `select_roi.py`. Run with `--verbose --imgsz 960` to see whether people are detected |
| `cv2.imshow` error on a server/Colab | no display available: omit `--show` |
| `annotated.mp4` empty/unplayable | install a standard video player/codecs (file uses `mp4v`); or open with VLC |
| `ValueError: Unknown key ...` | typo in YAML; the message lists allowed keys |
| `must be [x, y] with values in 0..1` | coordinates must be normalized; use `scripts/select_roi.py` |

## 13. Suggested Git workflow

```bash
git add cctv/geometry.py cctv/events.py cctv/config.py && git commit -m "Add geometry, events and config modules"
git add cctv/tracking.py cctv/analytics.py && git commit -m "Add YOLO tracking adapter and line/zone analytics"
git add cctv/pipeline.py cctv/visualize.py cctv/heatmap.py cctv/__main__.py && git commit -m "Add pipeline, visualization and CLI"
git add tests pytest.ini && git commit -m "Add unit and end-to-end tests"
git add README.md docs scripts config requirements.txt && git commit -m "Add README, ROI tool and default config"
```

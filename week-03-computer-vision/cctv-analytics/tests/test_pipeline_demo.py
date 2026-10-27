"""End-to-end test: synthetic video + scripted tracker -> real Pipeline -> files on disk."""
import csv
import json

import cv2
import pytest

from cctv.demo import N_FRAMES, demo_config, demo_tracker, make_demo_video
from cctv.pipeline import Pipeline


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    video = make_demo_video(out / "in.mp4")
    summary = Pipeline(demo_config(), demo_tracker(), str(video), output_dir=str(out / "run")).run()
    return summary, out / "run"


def test_line_counts_match_the_scenario(run):
    summary, _ = run
    line = summary["lines"]["entrance"]
    assert (line["in"], line["out"]) == (3, 1)
    assert line["by_class"]["person"] == {"in": 2, "out": 1}
    assert line["by_class"]["car"] == {"in": 1, "out": 0}


def test_zone_stats_and_alerts(run):
    summary, _ = run
    zone = summary["zones"]["restricted_area"]
    assert zone["total_entries"] == 1 and zone["peak_occupancy"] == 1 and zone["alerts"] == 2
    assert summary["event_counts"]["intrusion"] == 1
    assert summary["event_counts"]["loitering"] == 1


def test_all_frames_processed(run):
    assert run[0]["frames_processed"] == N_FRAMES


def test_output_files_exist(run):
    _, out = run
    for name in ["annotated.mp4", "events.csv", "events.jsonl", "summary.json", "heatmap.png"]:
        assert (out / name).exists(), name
    assert len(list((out / "alerts").glob("*.jpg"))) == 2  # intrusion + loitering snapshots


def test_annotated_video_has_all_frames(run):
    cap = cv2.VideoCapture(str(run[1] / "annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N_FRAMES
    cap.release()


def test_event_files_are_consistent(run):
    summary, out = run
    with open(out / "events.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(out / "events.jsonl") as f:
        jsonl = [json.loads(l) for l in f]
    assert len(rows) == len(jsonl) == sum(summary["event_counts"].values())
    assert [r["type"] for r in rows] == [j["type"] for j in jsonl]
    ts = [float(r["t"]) for r in rows]
    assert ts == sorted(ts)  # chronological


def test_bad_source_raises(tmp_path):
    with pytest.raises(RuntimeError, match="Cannot open"):
        Pipeline(demo_config(), demo_tracker(), str(tmp_path / "missing.mp4"),
                 output_dir=str(tmp_path / "o")).run()


def test_max_frames_limits_processing(tmp_path):
    video = make_demo_video(tmp_path / "in.mp4")
    s = Pipeline(demo_config(), demo_tracker(), str(video), output_dir=str(tmp_path / "o"),
                 save_video=False).run(max_frames=50)
    assert s["frames_processed"] == 50

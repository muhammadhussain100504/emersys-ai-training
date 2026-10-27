"""Optional smoke test with the real model. Skipped automatically if ultralytics or the
weights are not available (e.g. no internet)."""
import cv2
import pytest

pytestmark = pytest.mark.model


def test_real_yolo_tracker_detects_people_on_sample_image():
    pytest.importorskip("ultralytics")
    from ultralytics.utils import ASSETS

    from cctv.tracking import YoloTracker

    try:
        tracker = YoloTracker("yolo11n.pt", conf=0.3, classes=[0, 5])
    except Exception as exc:  # weights could not be downloaded
        pytest.skip(f"weights unavailable: {exc}")

    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    assert frame is not None
    tracks = tracker.update(frame)
    names = {t.cls_name for t in tracks}
    assert "person" in names
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        assert x2 > x1 and y2 > y1 and t.track_id >= 0

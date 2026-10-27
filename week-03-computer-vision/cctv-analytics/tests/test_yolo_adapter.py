"""Tests the YoloTracker conversion code with a fake Ultralytics model (no weights needed)."""
import numpy as np

from cctv.tracking import YoloTracker


class FakeTensor:
    def __init__(self, arr):
        self.a = np.array(arr)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def int(self):
        return FakeTensor(self.a.astype(int))

    def tolist(self):
        return self.a.tolist()


class FakeBoxes:
    def __init__(self, xyxy, ids, cls, conf):
        self.xyxy, self.id, self.cls, self.conf = (FakeTensor(xyxy), FakeTensor(ids) if ids is not None else None,
                                                   FakeTensor(cls), FakeTensor(conf))


class FakeResult:
    names = {0: "person", 2: "car"}

    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, result):
        self.result, self.kwargs = result, None

    def track(self, frame, **kwargs):
        self.kwargs = kwargs
        return [self.result]


def make_tracker(result):
    t = YoloTracker.__new__(YoloTracker)  # skip __init__ (it would import ultralytics)
    t.model, t.tracker, t.conf, t.iou, t.imgsz, t.device, t.classes = (
        FakeModel(result), "bytetrack.yaml", 0.4, 0.5, 640, None, [0, 2])
    return t


def test_results_are_converted_to_tracks():
    boxes = FakeBoxes([[10, 20, 50, 120], [200, 100, 300, 160]], [7, 9], [0, 2], [0.91, 0.55])
    tracks = make_tracker(FakeResult(boxes)).update(frame=None)
    assert [(t.track_id, t.cls_name) for t in tracks] == [(7, "person"), (9, "car")]
    assert tracks[0].bbox == (10.0, 20.0, 50.0, 120.0)
    assert tracks[0].anchor == (30.0, 120.0)
    assert tracks[1].conf == 0.55


def test_no_ids_means_no_tracks():
    boxes = FakeBoxes([[10, 20, 50, 120]], None, [0], [0.9])  # tracker has not confirmed a track yet
    assert make_tracker(FakeResult(boxes)).update(frame=None) == []


def test_tracking_parameters_are_forwarded():
    tracker = make_tracker(FakeResult(FakeBoxes([[0, 0, 1, 1]], [1], [0], [0.9])))
    tracker.update(frame=None)
    kw = tracker.model.kwargs
    assert kw["persist"] is True and kw["tracker"] == "bytetrack.yaml"
    assert kw["conf"] == 0.4 and kw["classes"] == [0, 2]

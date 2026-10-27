from cctv.analytics import LineCounter
from tests.helpers import person

LINE = LineCounter("door", (0, 100), (200, 100), deadband_px=3)  # horizontal, "in" = moving down (+y)


def run(counter, positions, tid=1, start_frame=0, **kw):
    events = []
    for i, (x, y) in enumerate(positions):
        events += counter.update([person(tid, x, y, **kw)], start_frame + i, i / 30)
    return events


def fresh():
    return LineCounter("door", (0, 100), (200, 100), deadband_px=3)


def test_counts_in():
    c = fresh()
    ev = run(c, [(100, 80), (100, 90), (100, 110), (100, 120)])
    assert c.counts == {"in": 1, "out": 0}
    assert [e.type for e in ev] == ["line_in"]


def test_counts_out():
    c = fresh()
    run(c, [(100, 120), (100, 110), (100, 90), (100, 80)])
    assert c.counts == {"in": 0, "out": 1}


def test_jitter_inside_deadband_not_counted():
    c = fresh()
    run(c, [(100, 80), (100, 99), (100, 101), (100, 99), (100, 102), (100, 98)])
    assert c.counts == {"in": 0, "out": 0}


def test_in_then_back_out_counts_both():
    c = fresh()
    run(c, [(100, 80), (100, 120), (100, 80)])
    assert c.counts == {"in": 1, "out": 1}


def test_walking_around_end_of_line_not_counted():
    c = fresh()
    run(c, [(250, 80), (250, 120)])  # x=250 is beyond the segment (0..200)
    assert c.counts == {"in": 0, "out": 0}


def test_starting_past_the_line_is_not_counted():
    c = fresh()
    run(c, [(100, 120), (100, 130), (100, 140)])
    assert c.counts == {"in": 0, "out": 0}


def test_each_track_counted_independently():
    c = fresh()
    for i, (y1, y2) in enumerate([(80, 120), (120, 80), (70, 130)]):
        c.update([person(i, 50, y1)], 0, 0)
        c.update([person(i, 50, y2)], 1, 0.03)
    assert c.counts == {"in": 2, "out": 1}


def test_invert_swaps_direction():
    c = LineCounter("door", (0, 100), (200, 100), invert=True)
    run(c, [(100, 80), (100, 120)])
    assert c.counts == {"in": 0, "out": 1}


def test_class_filter():
    c = LineCounter("door", (0, 100), (200, 100), classes=[0])
    run(c, [(100, 80), (100, 120)], cls_id=2, name="car")
    assert c.counts == {"in": 0, "out": 0}


def test_by_class_breakdown():
    c = fresh()
    run(c, [(100, 80), (100, 120)], tid=1)
    run(c, [(100, 80), (100, 120)], tid=2, cls_id=2, name="car")
    assert c.by_class["person"]["in"] == 1 and c.by_class["car"]["in"] == 1


def test_stale_state_is_pruned():
    c = LineCounter("door", (0, 100), (200, 100), max_age_frames=10)
    c.update([person(1, 100, 80)], 0, 0)
    c.update([], 50, 1.6)
    assert c._state == {}

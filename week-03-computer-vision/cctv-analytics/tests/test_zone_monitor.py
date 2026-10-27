from cctv.analytics import ZoneMonitor
from tests.helpers import person

SQUARE = [(100, 100), (200, 100), (200, 200), (100, 200)]


def step(z, frame, tracks, fps=10):
    return z.update(tracks, frame, frame / fps)


def types(events):
    return [e.type for e in events]


def test_enter_and_exit_with_dwell_time():
    z = ZoneMonitor("room", SQUARE, exit_frames=2)
    assert types(step(z, 0, [person(1, 50, 150)])) == []
    assert types(step(z, 1, [person(1, 150, 150)])) == ["zone_enter"]
    assert z.occupancy == 1
    step(z, 2, [person(1, 150, 150)])
    step(z, 10, [person(1, 150, 150)])
    step(z, 11, [person(1, 250, 150)])
    ev = step(z, 12, [person(1, 250, 150)])  # second frame outside -> exit
    assert types(ev) == ["zone_exit"]
    assert ev[0].details["reason"] == "left"
    assert ev[0].details["dwell_seconds"] == 1.1  # t=1.2 exit minus t=0.1 enter
    assert z.occupancy == 0 and z.total_entries == 1 and z.peak_occupancy == 1


def test_border_jitter_does_not_create_multiple_visits():
    z = ZoneMonitor("room", SQUARE, exit_frames=5)
    pts = [150, 250, 150, 250, 150, 250, 150]  # in/out/in/out...
    for f, x in enumerate(pts):
        step(z, f, [person(1, x, 150)])
    assert z.total_entries == 1


def test_restricted_zone_raises_intrusion():
    z = ZoneMonitor("vault", SQUARE, restricted=True)
    ev = step(z, 0, [person(1, 150, 150)])
    assert types(ev) == ["zone_enter", "intrusion"]
    assert z.alerts == 1


def test_loitering_fires_once():
    z = ZoneMonitor("room", SQUARE, loiter_seconds=2.0)
    fired = []
    for f in range(0, 60):
        fired += types(step(z, f, [person(1, 150, 150)]))
    assert fired.count("loitering") == 1


def test_lost_track_closes_visit():
    z = ZoneMonitor("room", SQUARE, lost_frames=5)
    step(z, 0, [person(1, 150, 150)])
    ev = []
    for f in range(1, 10):
        ev += step(z, f, [])
    assert types(ev) == ["zone_exit"] and ev[0].details["reason"] == "lost"


def test_peak_occupancy_and_multiple_people():
    z = ZoneMonitor("room", SQUARE)
    step(z, 0, [person(1, 150, 150)])
    step(z, 1, [person(1, 150, 150), person(2, 160, 160), person(3, 170, 170)])
    assert z.occupancy == 3 and z.peak_occupancy == 3 and z.total_entries == 3


def test_class_filter_ignores_other_classes():
    z = ZoneMonitor("room", SQUARE, classes=[0])
    assert step(z, 0, [person(1, 150, 150, cls_id=2, name="car")]) == []


def test_finalize_closes_open_visits():
    z = ZoneMonitor("room", SQUARE)
    step(z, 0, [person(1, 150, 150)])
    ev = z.finalize(30, 3.0)
    assert types(ev) == ["zone_exit"] and ev[0].details["reason"] == "end"
    assert z.dwell_times == [3.0]

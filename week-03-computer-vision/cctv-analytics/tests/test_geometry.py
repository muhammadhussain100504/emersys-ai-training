import pytest

from cctv.geometry import crossing_param, denormalize, point_in_polygon, signed_distance

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


def test_point_in_polygon():
    assert point_in_polygon((5, 5), SQUARE)
    assert not point_in_polygon((15, 5), SQUARE)
    assert not point_in_polygon((-1, 5), SQUARE)


def test_point_in_concave_polygon():
    # "L" shape: the notch (7, 7) is outside
    ell = [(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)]
    assert point_in_polygon((2, 8), ell)
    assert not point_in_polygon((7, 7), ell)


def test_signed_distance_sides_and_magnitude():
    a, b = (0, 0), (10, 0)  # horizontal line, normal points to +y
    assert signed_distance((5, 4), a, b) == pytest.approx(4)
    assert signed_distance((5, -3), a, b) == pytest.approx(-3)
    assert signed_distance((99, 0), a, b) == pytest.approx(0)


def test_signed_distance_degenerate_line():
    with pytest.raises(ValueError):
        signed_distance((1, 1), (2, 2), (2, 2))


def test_crossing_param_inside_and_outside_segment():
    a, b = (0, 0), (10, 0)
    # crossing in the middle of the segment
    assert crossing_param((5, -2), (5, 2), -2, 2, a, b) == pytest.approx(0.5)
    # crossing beyond the end of the segment (x = 15)
    assert crossing_param((15, -2), (15, 2), -2, 2, a, b) > 1.0


def test_denormalize():
    assert denormalize([(0.5, 0.25)], 640, 480) == [(320.0, 120.0)]

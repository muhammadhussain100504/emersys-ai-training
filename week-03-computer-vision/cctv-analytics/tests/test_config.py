import pytest

from cctv.config import load_config, parse_config


def test_default_config_file_is_valid():
    cfg = load_config("config/default.yaml")
    assert cfg.analytics.lines and cfg.analytics.zones
    assert cfg.model.weights.endswith(".pt")


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="Unknown key"):
        parse_config({"model": {"confidence": 0.5}})  # typo: should be "conf"


def test_non_normalized_coordinates_rejected():
    bad = {"analytics": {"lines": [{"name": "x", "p1": [10, 20], "p2": [300, 20]}]}}
    with pytest.raises(ValueError, match="normalized"):
        parse_config(bad)


def test_zone_needs_three_points():
    bad = {"analytics": {"zones": [{"name": "z", "polygon": [[0, 0], [1, 1]]}]}}
    with pytest.raises(ValueError, match="at least 3"):
        parse_config(bad)


def test_empty_config_uses_defaults():
    cfg = parse_config({})
    assert cfg.model.conf == 0.35 and cfg.analytics.lines == []


def test_display_limits_have_defaults():
    cfg = parse_config({})
    assert (cfg.output.display_max_width, cfg.output.display_max_height) == (1280, 720)

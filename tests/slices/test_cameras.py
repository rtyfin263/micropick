"""Slice picking's three cameras: their modes, and a device one camera's at
most."""

import sys

from micropick.slices.cameras import (MODES, ROLES, assign, device_of,
                                      mode_for, set_devices, spec_for)
from micropick.slices.store import SliceState


def test_the_bench_mode_when_the_device_offers_it():
    sizes = [(640, 480), (2592, 1944), (1920, 1080)]
    assert mode_for("upper", sizes) == (2592, 1944)


def test_else_the_largest_four_by_three_no_wider():
    sizes = [(640, 480), (1600, 1200), (1920, 1080), (4656, 3496)]
    assert mode_for("upper", sizes) == (1600, 1200)


def test_else_the_largest_no_wider():
    assert mode_for("lower", [(1280, 720), (1920, 1080)]) == (1920, 1080)


def test_the_bench_mode_when_the_modes_are_not_known():
    assert mode_for("lower", []) == MODES["lower"]


def test_the_lower_camera_keeps_its_focus_and_is_shown_whole():
    spec = spec_for("lower", "Arducam", [(4000, 3000)])
    assert spec["default_resolution"] == [4000, 3000]
    assert spec["controls"]["autofocus"] == 0.0
    assert "focus" in spec["controls"]
    # The washing plate fills the picture: not the main program's 0.5.
    assert spec["crop"] == 1.0
    assert spec["backend"] == ("dshow" if sys.platform == "win32" else None)


def test_a_device_given_to_another_camera_swaps_them():
    current = {"microscope": "Digital Microscope", "upper": "A", "lower": "B"}
    assert assign(current, "upper", "B") == {"upper": "B", "lower": "A"}


def test_a_device_no_camera_had_changes_only_that_camera():
    current = {"microscope": "M", "upper": None, "lower": None}
    assert assign(current, "lower", "B") == {"lower": "B"}


def test_the_same_device_again_changes_nothing():
    assert assign({"microscope": "M", "upper": "A"}, "upper", "A") == {}


def test_a_device_taken_from_a_camera_leaves_it_without_one():
    current = {"microscope": "M", "upper": None, "lower": "B"}
    assert assign(current, "upper", "B") == {"upper": "B", "lower": None}


def test_the_microscope_is_the_device_kept_before_there_were_three():
    """A slices.json from before keeps its microscope, and the map with it."""
    state = SliceState.model_validate({"device": "Digital Microscope"})
    assert device_of(state, "microscope") == "Digital Microscope"
    assert device_of(state, "upper") is None
    assert state.shown == "microscope"
    set_devices(state, {"upper": "A", "lower": "B"})
    assert [device_of(state, role) for role in ROLES] == [
        "Digital Microscope", "A", "B"]

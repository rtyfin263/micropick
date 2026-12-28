"""Slice picking's three cameras: their modes, and a device one camera's at
most."""

import sys

import pytest

from micropick.slices.cameras import (
    MODES,
    ROLES,
    assign,
    device_of,
    mode_for,
    rotated,
    rotation_of,
    set_devices,
    set_rotation,
    spec_for,
)
from micropick.slices.rig import SliceRefused
from micropick.slices.store import OverviewMatch, SliceState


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


class _Camera:
    """A camera reading one 4000 x 3000 frame, its top left marked."""

    resolution = (4000, 3000)
    label = "underview_cam"

    def __init__(self):
        import numpy as np
        self.frame = np.zeros((3000, 4000, 3), np.uint8)
        self.frame[0, 0] = 255

    def read(self):
        return True, self.frame

    def read_after(self, t, **kwargs):
        return self.frame


def test_a_quarter_turn_turns_the_frame_and_its_resolution():
    turned = rotated(_Camera(), 270)
    ok, frame = turned.read()
    assert ok and frame.shape[:2] == (4000, 3000)
    assert turned.resolution == (3000, 4000)
    # Counterclockwise: the top left goes to the bottom left.
    assert frame[3999, 0, 0] == 255
    assert turned.read_after(0.0, skip=2).shape[:2] == (4000, 3000)
    assert turned.label == "underview_cam"


def test_no_turn_is_the_camera_itself():
    camera = _Camera()
    assert rotated(camera, 0) is camera


def test_a_new_rotation_forgets_the_lower_map():
    state = SliceState(lower_matrix=[[0.01, 0, 1], [0, 0.01, 2]],
                       lower_map_resolution=(4000, 3000), lower_map_z_mm=70.0)
    assert set_rotation(state, "lower", 270) == "Calibrate the lower camera again."
    assert rotation_of(state, "lower") == 270
    assert state.lower_matrix is None and state.lower_map_z_mm is None
    assert set_rotation(state, "lower", 270) == ""
    assert set_rotation(state, "lower", 0) == ""
    assert state.rotations == {}


def test_the_microscope_is_never_turned():
    state = SliceState()
    assert rotation_of(state, "microscope") == 0
    with pytest.raises(ValueError):
        set_rotation(state, "microscope", 90)


def test_the_upper_camera_is_not_turned_under_its_overview():
    state = SliceState(overview_pose=(1.0, 2.0, 3.0))
    state.overview_match = OverviewMatch(matrix=[[1, 0, 0], [0, 1, 0]],
                                         scale=1.0, turn_deg=0.0, score=0.5,
                                         micro_size=(1600, 1200),
                                         upper_size=(2592, 1944))
    with pytest.raises(SliceRefused):
        set_rotation(state, "upper", 90)
    assert rotation_of(state, "upper") == 0

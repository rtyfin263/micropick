"""The tool's points from the robot's axis: the corner, the needle's mouth
and the holder, measured on the mock and found on the bench photos."""

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from micropick.slices import rig as rig_module
from micropick.slices import tool
from micropick.slices.calibration import CalibrationRefused
from micropick.slices.corner import find_corner
from micropick.slices.limits import NeedsHand
from micropick.slices.mock import (
    CORNER_FROM_AXIS,
    DEVICE,
    FOCUS_Z,
    NEEDLE_FROM_CORNER,
    START,
    mock_robot,
    open_mock_microscope,
)
from micropick.slices.rig import Rig
from micropick.slices.store import SliceState

DATA = Path(__file__).with_name("data")
# The bench's map of 2026-12-07 (five points at Z 93.02).
BENCH = ((0.00377, -0.000103, 291.697487), (-0.000109, -0.003837, 139.191106))


def photo(name):
    return cv2.imread(str(DATA / f"{name}.jpg"))


def test_the_mouth_is_found_on_the_bench_photos():
    mouth = tool.find_mouth(photo("corner_center"), 0.00381)
    assert mouth is not None
    assert np.hypot(mouth.center[0] - 702, mouth.center[1] - 484) < 4
    # Cut by the picture's edge: no middle to trust.
    assert tool.find_mouth(photo("corner_edge_of_picture"), 0.00381) is None


def test_the_needle_sits_the_same_on_the_tool_after_a_remount():
    """In the L's own axes the mouth comes out the same, though the tool
    turned 3 degrees and moved 0.3 mm."""
    found = []
    for name in ("corner_center", "corner_remounted"):
        frame = photo(name)
        corner = find_corner(frame)
        mouth = tool.find_mouth(frame, 0.00381)
        linear = np.array(BENCH)[:, :2]
        offset = linear @ (np.array(mouth.center) - np.array(corner.point))
        axes = tool.blade_axes(BENCH, corner.across_out, corner.up_out)
        found.append(tool.in_l(offset, axes))
    assert np.hypot(*np.subtract(*found)) < tool.NEEDLE_CHANGE_MM


def test_the_corner_from_the_axis():
    """The axis seen at q0 from P0: the corner is where M puts the robot
    less where the axis is."""
    matrix = ((0.004, 0.0, 290.0), (0.0, -0.004, 140.0))
    # The axis at pixel (800, 600) with the robot at (294.4, 136.8): the
    # corner's map puts the robot at (293.2, 137.6) for that pixel.
    offset = tool.corner_from_axis(matrix, (800, 600), (294.4, 136.8, 93.0))
    assert offset == pytest.approx((1.2, -0.8))


def test_the_l_axes_go_both_ways():
    axes = tool.blade_axes(BENCH, (-1.0, -0.01), (-0.05, -1.0))
    point = (0.9, 0.7)
    assert tool.in_l(tool.from_l(point, axes), axes) == pytest.approx(point)
    assert abs(axes[0] @ axes[1]) < 1e-9


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    monkeypatch.setattr(Rig._corner_at, "__defaults__", (0.0,))
    monkeypatch.setattr(rig_module, "FOCUS_SETTLE_S", 0.0)
    monkeypatch.setattr(rig_module, "FRAMES_AFTER_SETTLING", 0)
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    camera = open_mock_microscope(connected.api)
    connected.test_camera = camera
    yield connected
    camera.close()


def at(rig, pose):
    rig.api._pos = np.array(pose, dtype=float)


def test_the_whole_tool_on_the_mock(rig):
    camera, stop = rig.test_camera, threading.Event()
    rig.register_manual_tip(51.83)                  # the tool on, told
    at(rig, START)
    rig.calibrate(camera, DEVICE, 0.5, cancel=stop)
    assert rig.state.blade_across_px is not None

    said = rig.measure_needle(camera, DEVICE, cancel=stop).said
    assert said == "Needle measured and saved."
    assert rig.pose()[2] == pytest.approx(START[2], abs=0.01)   # back up

    rig.drop_in_place()                             # the tool off
    rig.api.tool_on = False
    at(rig, (START[0] + CORNER_FROM_AXIS[0], START[1] + CORNER_FROM_AXIS[1],
             FOCUS_Z + 0.1))
    rig.measure_axis(camera, DEVICE, cancel=stop)

    found = tool.points(rig.state)
    assert found.corner == pytest.approx(CORNER_FROM_AXIS, abs=0.02)
    assert found.needle == pytest.approx(
        np.add(CORNER_FROM_AXIS, NEEDLE_FROM_CORNER), abs=0.02)
    assert found.holder is None
    rig.set_holder(2.0, 1.5, 2.6)
    assert tool.points(rig.state).holder is not None


def test_a_new_calibration_wants_the_needle_again(rig):
    camera, stop = rig.test_camera, threading.Event()
    rig.register_manual_tip(51.83)
    at(rig, START)
    rig.calibrate(camera, DEVICE, 0.5, cancel=stop)
    rig.measure_needle(camera, DEVICE, cancel=stop)
    rig.state.axis_pixel, rig.state.axis_pose = (800.0, 600.0), START
    rig.state.axis_device = rig.state.map_device
    rig.state.axis_resolution = rig.state.map_resolution
    assert tool.points(rig.state).needle is not None
    rig.calibrate(camera, DEVICE, 0.5, cancel=stop)    # a new mounting
    assert tool.points(rig.state).needle is None


def test_the_axis_wants_the_tool_off_and_the_needle_on(rig):
    camera, stop = rig.test_camera, threading.Event()
    at(rig, START)
    rig.calibrate(camera, DEVICE, 0.5, cancel=stop)
    with pytest.raises(CalibrationRefused, match="Put the tool on"):
        rig.measure_needle(camera, DEVICE, cancel=stop)
    rig.register_manual_tip(51.83)
    with pytest.raises(CalibrationRefused, match="Take the tool off"):
        rig.measure_axis(camera, DEVICE, cancel=stop)


def test_a_nozzle_off_the_middle_asks_for_a_hand(rig):
    camera, stop = rig.test_camera, threading.Event()
    at(rig, START)
    rig.calibrate(camera, DEVICE, 0.5, cancel=stop)
    rig.api.tool_on = False
    at(rig, (START[0] - 0.6, START[1] - 1.1, FOCUS_Z))   # the hole to one side
    with pytest.raises(NeedsHand, match="nozzle to the middle"):
        rig.measure_axis(camera, DEVICE, cancel=stop)


def test_the_holder_goes_over_the_well():
    assert tool.well_offset((1.9, -0.7)) == (-1.9, 0.7)

def test_blades_off_square_are_said(rig):
    camera, stop = rig.test_camera, threading.Event()
    at(rig, START)
    said = rig.calibrate(camera, DEVICE, 0.5, cancel=stop).said
    assert "from square" not in said
    rig.state.blade_square_tol_deg = -1.0          # any angle is too far
    at(rig, START)
    said = rig.calibrate(camera, DEVICE, 0.5, cancel=stop).said
    assert said.endswith("from square: check the holder.")


def test_the_mouth_is_parted_from_the_needles_dark_side():
    # The bench (2026-12-28): the needle's side, nearly as dark as its mouth
    # and running to the picture's edge, joined to the mouth but by the
    # rim's thin light. At the first darkness they were one blob, cut by
    # the edge, and no mouth was found.
    frame = np.full((1200, 1600), 190, np.uint8)
    cv2.line(frame, (200, 0), (560, 400), 13, 160)       # the needle's side
    cv2.circle(frame, (580, 420), 112, 45, -1)           # the rim's light
    cv2.circle(frame, (580, 420), 100, 0, -1)            # the mouth
    mouth = tool.find_mouth(frame, 0.0039)
    assert mouth is not None
    assert np.hypot(mouth.center[0] - 580, mouth.center[1] - 420) < 3
    assert 0.7 < mouth.diameter_mm < 0.85

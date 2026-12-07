"""The height where the blade is sharpest, found by stepping through it."""

import threading

import numpy as np
import pytest

from micropick.slices import focus
from micropick.slices import rig as rig_module
from micropick.slices.calibration import CalibrationRefused
from micropick.slices.mock import FOCUS_Z, START, mock_robot, \
    open_mock_microscope
from micropick.slices.rig import Rig
from micropick.slices.store import SliceState


def test_the_heights_go_from_the_top_down():
    zs = focus.heights(93.0, 0.5, 0.05)
    assert len(zs) == 21
    assert zs[0] == pytest.approx(93.5)
    assert zs[-1] == pytest.approx(92.5)
    assert all(a > b for a, b in zip(zs, zs[1:]))


def test_the_parabola_finds_the_top_between_steps():
    zs = focus.heights(93.0, 0.5, 0.05)
    scores = [-(z - 93.02) ** 2 for z in zs]
    best, inside = focus.best_height(zs, scores)
    assert inside
    assert best == pytest.approx(93.02, abs=1e-6)


def test_the_sharpest_at_an_end_is_said():
    zs = focus.heights(93.0, 0.5, 0.05)
    best, inside = focus.best_height(zs, [-z for z in zs])
    assert not inside
    assert best == pytest.approx(92.5)


def test_a_blur_lowers_the_score():
    import cv2
    from micropick.slices.mock import l_corner
    sharp = l_corner((1600, 1200), (800, 600))
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    assert (focus.sharpness(sharp, (800, 600))
            > 2 * focus.sharpness(blurred, (800, 600)))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    monkeypatch.setattr(Rig._corner_at, "__defaults__", (0.0,))
    monkeypatch.setattr(rig_module, "FOCUS_SETTLE_S", 0.0)
    monkeypatch.setattr(rig_module, "FRAMES_AFTER_SETTLING", 0)
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    return connected


def test_the_mock_is_focused_where_it_is_sharp(rig):
    rig.api._pos = np.array((START[0], START[1], FOCUS_Z + 0.22))
    camera = open_mock_microscope(rig.api)
    try:
        reached = rig.focus(camera, cancel=threading.Event())
    finally:
        camera.close()
    assert reached.pose[2] == pytest.approx(FOCUS_Z, abs=0.03)
    assert reached.said.startswith("Sharpest at Z ")


def test_stopped_the_tool_goes_back(rig):
    start = (START[0], START[1], FOCUS_Z + 0.1)
    rig.api._pos = np.array(start)
    camera = open_mock_microscope(rig.api)
    stop = threading.Event()
    stop.set()
    try:
        with pytest.raises(CalibrationRefused, match="Stopped"):
            rig.focus(camera, cancel=stop)
    finally:
        camera.close()
    assert rig.pose()[2] == pytest.approx(start[2], abs=0.01)


def test_off_the_middle_it_asks_for_a_hand(rig):
    from micropick.slices.limits import NeedsHand
    start = (START[0] + 2.0, START[1], FOCUS_Z)    # ~500 px to one side
    rig.api._pos = np.array(start)
    camera = open_mock_microscope(rig.api)
    try:
        with pytest.raises(NeedsHand, match="middle of the picture"):
            rig.focus(camera, cancel=threading.Event())
    finally:
        camera.close()
    assert rig.pose() == pytest.approx(start, abs=0.01)


def test_the_focus_past_the_range_asks_for_a_hand(rig):
    from micropick.slices.limits import NeedsHand
    start = (START[0], START[1], FOCUS_Z + 0.6)
    rig.api._pos = np.array(start)
    camera = open_mock_microscope(rig.api)
    try:
        with pytest.raises(NeedsHand, match="by hand"):
            rig.focus(camera, cancel=threading.Event())
    finally:
        camera.close()
    assert rig.pose()[2] == pytest.approx(start[2], abs=0.01)


def test_the_limits():
    from micropick.slices.limits import off_middle, too_far
    assert off_middle((800, 600), (1600, 1200)) == ""
    assert off_middle((1150, 850), (1600, 1200)) == ""
    assert off_middle((1250, 600), (1600, 1200))
    assert off_middle((800, 100), (1600, 1200))
    start = (294.0, 133.0, 93.0)
    assert too_far(start, (296.0, 135.0, 93.0)) == ""      # 2.8 mm across
    assert too_far(start, (297.0, 135.0, 93.0))            # 3.6 mm across
    assert too_far(start, (294.0, 133.0, 90.5)) == ""      # 2.5 mm down
    assert too_far(start, (294.0, 133.0, 89.5))            # 3.5 mm down
    assert too_far(start, (294.0, 133.0, 99.0)) == ""      # up is free

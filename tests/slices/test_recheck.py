"""Step 1: before the cut, the cuts round the cuboid found again in the
picture now, and the corner moved by the slice's drift."""

import threading

import cv2
import numpy as np
import pytest

from micropick.slices import recheck
from micropick.slices.calibration import PixelToRobot
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState

PITCH = 100
MM_PER_PX = 0.004
CELL = ((800, 600), (900, 600), (900, 700), (800, 700))


def cuts(shift=(0.0, 0.0), seed=0):
    """A chopped slice: dark cuts every pitch, a little texture, moved by
    `shift` pixels (sub-pixel through a warp)."""
    rng = np.random.default_rng(seed)
    frame = np.full((1200, 1600), 170, np.float32)
    for c in range(0, 1600, PITCH):
        frame[:, c:c + 3] = 60
    for r in range(0, 1200, PITCH):
        frame[r:r + 3, :] = 60
    blobs = rng.integers(0, 1600, (400, 2))
    for x, y in blobs:
        cv2.circle(frame, (int(x), int(y % 1200)), 6, 120, -1)
    move = np.float32(((1, 0, shift[0]), (0, 1, shift[1])))
    frame = cv2.warpAffine(frame, move, (1600, 1200),
                           borderMode=cv2.BORDER_REFLECT)
    frame += rng.normal(0, 3, frame.shape).astype(np.float32)
    return cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8),
                        cv2.COLOR_GRAY2BGR)


def test_the_drift_is_found():
    found = recheck.drift(cuts(), cuts((7.4, -4.2), seed=0), CELL, MM_PER_PX)
    assert found.shift == pytest.approx((7.4, -4.2), abs=0.3)
    assert found.score > recheck.MIN_MATCH


def test_no_drift_is_none():
    found = recheck.drift(cuts(), cuts(), CELL, MM_PER_PX)
    assert found.shift == pytest.approx((0.0, 0.0), abs=0.2)


def test_another_picture_is_not_found():
    other = np.full((1200, 1600, 3), 150, np.uint8)
    cv2.randn(other, 150, 20)
    with pytest.raises(recheck.NotFound, match="Find the grid again"):
        recheck.drift(cuts(), other, CELL, MM_PER_PX)


def test_by_the_edge_what_is_in_view_is_looked_at():
    edge = ((0, 0), (100, 0), (100, 100), (0, 100))
    found = recheck.drift(cuts(), cuts((-6.0, 3.0)), edge, MM_PER_PX)
    assert found.shift == pytest.approx((-6.0, 3.0), abs=0.3)
    out = ((-150, -150), (-50, -150), (-50, -50), (-150, -50))
    with pytest.raises(recheck.NotFound, match="edge"):
        recheck.drift(cuts(), cuts(), out, MM_PER_PX)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    connected.register_manual_tip(51.83)
    connected.state.map_z_mm = 70.0
    return connected


PIXEL_MAP = PixelToRobot(((MM_PER_PX, 0.0, 100.0), (0.0, MM_PER_PX, 110.0)))


def test_the_cut_goes_where_the_slice_lies_now(rig, monkeypatch):
    monkeypatch.setattr(rig, "_frame_at",
                        lambda camera, settle, timeout=2.0: cuts((10.0, 5.0)))
    xy = tuple(PIXEL_MAP.robot(*CELL[2]))
    reached = rig.cut_free(xy, cancel=threading.Event(), camera=object(),
                           target=recheck.Target(cuts(), CELL, PIXEL_MAP))
    assert rig.cut_shift_px == pytest.approx((10.0, 5.0), abs=0.3)
    assert reached.pose[:2] == pytest.approx(
        PIXEL_MAP.robot(CELL[2][0] + 10.0, CELL[2][1] + 5.0), abs=0.005)
    assert reached.said.startswith("Drifted 45 µm.")


def test_not_found_again_nothing_is_cut(rig, monkeypatch):
    other = np.full((1200, 1600, 3), 150, np.uint8)
    cv2.randn(other, 150, 20)
    monkeypatch.setattr(rig, "_frame_at",
                        lambda camera, settle, timeout=2.0: other)
    xy = tuple(PIXEL_MAP.robot(*CELL[2]))
    with pytest.raises(SliceRefused, match="Find the grid again"):
        rig.cut_free(xy, cancel=threading.Event(), camera=object(),
                     target=recheck.Target(cuts(), CELL, PIXEL_MAP))
    assert rig.cut_at is None
    assert not [call for call in rig.api.calls
                if call[0] == "move_with_speed" and call[2] == 0.5]

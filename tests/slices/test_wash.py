"""The washing plate: the cuboid let out over the lower camera's middle, in
and out again, then the cuboids there counted."""

import threading

import cv2
import numpy as np
import pytest

from micropick.slices import tool, wash
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState

LOWER = ((0.01, 0.0, 180.0), (0.0, 0.01, 100.0))      # 10 µm a pixel


def test_only_boxes_of_a_cuboids_size_count():
    boxes = [(0, 0, 40, 40), (0, 0, 10, 10), (0, 0, 40, 200), (0, 0, 70, 60)]
    assert wash.of_size(boxes, 0.01, 0.4) == ((0, 0, 40, 40),
                                              (0, 0, 70, 60))
    assert wash.of_size(boxes, None, 0.4) == tuple(boxes)


def test_the_stand_in_counts_in_mock():
    frame = np.full((600, 800), 20, np.uint8)
    for x in (100, 400):
        cv2.rectangle(frame, (x, 200), (x + 40, 240), 230, -1)
    found = wash.Counter(mock=True).count(
        cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), mm_per_px=0.01)
    assert found.standin and found.n == 2
    assert found.said() == ("2 cuboids in the washing plate. "
                            "(Stand-in detector.)")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    state = SliceState(deck={}, lower_device="Lower", lower_camera_slot=3,
                       lower_camera_surface_mm=70.0, wash_wait_s=0.0)
    connected = Rig(state, api=mock_robot(), mock=True)
    connected.new_session()
    connected.register_manual_tip(51.83)
    return connected


def calibrated(rig):
    state = rig.state
    state.lower_matrix = [list(row) for row in LOWER]
    state.lower_map_device = "Lower"
    state.lower_map_resolution = (4000, 3000)


def test_the_lower_map_is_its_devices(rig):
    assert rig.lower_map() is None
    calibrated(rig)
    assert rig.lower_map().matrix == LOWER
    rig.state.lower_device = "Another"
    assert rig.lower_map() is None


def test_the_needle_over_the_middle(rig, monkeypatch):
    calibrated(rig)
    assert rig.wash_xy() == pytest.approx((200.0, 115.0))
    monkeypatch.setattr(tool, "needle_from_corner",
                        lambda state: np.array((0.3, -0.2)))
    assert rig.wash_xy() == pytest.approx((199.7, 115.2))


def test_a_wash_out_in_and_out_again(rig):
    with pytest.raises(SliceRefused, match="Pick a cuboid up first"):
        rig.wash(cancel=threading.Event())
    rig.aspirate(15.0, 10.0)              # the pick-up, tried three times
    with pytest.raises(SliceRefused, match="Calibrate the lower camera"):
        rig.wash(cancel=threading.Event())
    calibrated(rig)
    reached = rig.wash(cancel=threading.Event())
    liquid = [(call[0], call[1]) for call in rig.api.calls
              if call[0] in ("aspirate_in_place", "dispense_in_place")]
    assert liquid[-3:] == [("dispense_in_place", 15.0),
                           ("aspirate_in_place", 5.0),
                           ("dispense_in_place", 5.0)]
    assert rig.state.in_tip_ul == 0.0
    downs = [call[1] for call in rig.api.calls if call[0] == "move_with_speed"
             and call[2] == 1.0]
    assert downs[-1] == pytest.approx((200.0, 115.0, 71.0), abs=0.01)
    assert reached.pose[2] > 71.0                 # raised after
    assert reached.said.startswith("Washed.")


def test_a_wash_stopped_raises_the_tool(rig):
    calibrated(rig)
    rig.aspirate(5.0, 10.0)
    stop = threading.Event()
    stop.set()
    with pytest.raises(SliceRefused, match="Stopped"):
        rig.wash(cancel=stop)
    assert rig.pose()[2] > 71.0

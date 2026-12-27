"""Picked up or not: the microscope's picture before the cut against the
one after the tool has risen; down again while the cuboid lies where it
was dragged, at most `pick_retries` times."""

import threading

import cv2
import numpy as np
import pytest

from micropick.slices import check
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState


def square(x, y, side=100):
    return ((x, y), (x + side, y), (x + side, y + side), (x, y + side))


TARGET = square(500, 500)
SPOT = square(380, 380)
NEIGHBORS = {"R1C2": square(600, 500), "R2C1": square(500, 600)}
REGIONS = check.Regions(TARGET, SPOT, NEIGHBORS)


def picture(*cuboids, seed=0):
    """A gray picture with noise, and dark cuboids where named."""
    rng = np.random.default_rng(seed)
    frame = np.clip(rng.normal(180, 6, (1200, 1600)), 0, 255).astype(np.uint8)
    for polygon in cuboids:
        cv2.fillConvexPoly(frame, np.int32(polygon), 60)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


BEFORE = picture(TARGET, *NEIGHBORS.values())


def test_the_cell_cleared_and_the_spot_clear_is_picked():
    after = picture(*NEIGHBORS.values(), seed=1)
    verdict = check.compare(BEFORE, after, REGIONS, "R1C1")
    assert verdict == check.Verdict(check.PICKED, "R1C1 picked up.")


def test_the_cuboid_left_where_it_was_dragged_is_missed():
    after = picture(SPOT, *NEIGHBORS.values(), seed=1)
    assert check.compare(BEFORE, after, REGIONS).kind == check.MISSED


def test_a_neighbor_gone_or_the_cuboid_in_place_is_for_the_operator():
    after = picture(TARGET, *NEIGHBORS.values(), seed=1)
    verdict = check.compare(BEFORE, after, REGIONS, "R1C1")
    assert verdict.kind == check.OTHER and "still in place" in verdict.said
    after = picture(NEIGHBORS["R1C2"], seed=1)
    verdict = check.compare(BEFORE, after, REGIONS)
    assert verdict.kind == check.OTHER and "R2C1" in verdict.said


def test_a_change_of_light_everywhere_is_no_change():
    after = np.clip(picture(*NEIGHBORS.values(), seed=1).astype(int) + 30,
                    0, 255).astype(np.uint8)
    assert check.compare(BEFORE, after, REGIONS).kind == check.PICKED


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    connected.register_manual_tip(51.83)
    connected.state.map_z_mm = 70.0
    return connected


def dragged(rig, monkeypatch, *afters):
    """Cut with a picture before, dragged; then the pictures after, one a
    look."""
    frames = iter((BEFORE, *afters))
    monkeypatch.setattr(rig, "_frame_at", lambda camera, settle, timeout=2.0: next(frames))
    rig.cut_free((100.0, 120.0), cancel=threading.Event(), camera=object())
    x, y, _z = rig.cut_at
    rig.drag_out((x - 1.0, y - 1.0))


def aspirates(rig):
    return [call for call in rig.api.calls if call[0] == "aspirate_in_place"]


def test_a_pick_up_only_after_a_drag(rig):
    with pytest.raises(SliceRefused, match="Drag out first"):
        rig.pick_up(cancel=threading.Event())


def test_picked_at_once(rig, monkeypatch):
    dragged(rig, monkeypatch, picture(*NEIGHBORS.values(), seed=1))
    reached = rig.pick_up(cancel=threading.Event(), camera=object(),
                          regions=REGIONS, name="R1C1")
    assert reached.said == "R1C1 picked up."
    assert rig.pick_verdict.kind == check.PICKED
    assert len(aspirates(rig)) == 1
    assert rig.state.in_tip_ul == pytest.approx(5.0)
    # Risen slowly out of the liquid first, then to the travel height.
    slow = [call for call in rig.api.calls if call[0] == "move_with_speed"
            and call[2] == rig.state.pick_rise_speed_mm_s]
    assert slow[-1][1][2] == pytest.approx(73.0, abs=0.01)
    assert reached.pose[2] > 73.0
    assert rig.dragged_to is None


def test_missed_it_goes_down_again_twice_at_most(rig, monkeypatch):
    missed = picture(SPOT, *NEIGHBORS.values(), seed=1)
    dragged(rig, monkeypatch, missed, missed, missed)
    at = rig.dragged_to
    reached = rig.pick_up(cancel=threading.Event(), camera=object(),
                          regions=REGIONS, name="R1C1")
    assert reached.said is None
    assert rig.pick_verdict.kind == check.MISSED
    assert "3 tries" in rig.pick_verdict.said
    assert len(aspirates(rig)) == 3
    downs = [call[1] for call in rig.api.calls if call[0] == "move_with_speed"
             and call[2] == 1.0]
    assert downs[-1][2] == pytest.approx(at[2], abs=0.01)   # back down there


def test_missed_then_picked(rig, monkeypatch):
    dragged(rig, monkeypatch, picture(SPOT, *NEIGHBORS.values(), seed=1),
            picture(*NEIGHBORS.values(), seed=2))
    rig.pick_up(cancel=threading.Event(), camera=object(), regions=REGIONS)
    assert rig.pick_verdict.kind == check.PICKED
    assert len(aspirates(rig)) == 2


def test_without_a_picture_it_only_aspirates(rig):
    rig.cut_free((100.0, 120.0), cancel=threading.Event())
    x, y, _z = rig.cut_at
    rig.drag_out((x - 1.0, y - 1.0))
    reached = rig.pick_up(cancel=threading.Event(), camera=object(),
                          regions=REGIONS)
    assert reached.said == "Aspirated 5 µl."
    assert rig.pick_verdict is None

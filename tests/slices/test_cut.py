"""Every move down slows near its end, and a cuboid is cut free in layers,
worked into the cut at each, down to just under the membrane."""

import threading

import numpy as np
import pytest

from micropick.slices import approach, cut
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState

PLATE = "corning_96_wellplate_360ul_flat"
SLOT = 5
MEMBRANE = 70.0


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    connected.load(PLATE, SLOT)
    connected.register_manual_tip(51.83)
    connected.state.map_z_mm = MEMBRANE
    return connected


def slow_moves(rig):
    return [(call[1], call[2]) for call in rig.api.calls
            if call[0] == "move_with_speed"]


def test_a_long_way_down_slows_twice_and_a_short_one_once():
    assert approach.segments(100.0, 70.0) == [(75.0, None), (71.0, 5.0),
                                              (70.0, 1.0)]
    assert approach.segments(73.0, 70.0) == [(71.0, 5.0), (70.0, 1.0)]
    assert approach.segments(70.5, 70.0) == [(70.0, 1.0)]


def test_a_way_up_is_one_move_and_no_way_none():
    assert approach.segments(70.0, 80.0) == [(80.0, None)]
    assert approach.segments(70.0, 70.0) == []


def test_layers_go_down_a_step_at_a_time_to_the_bottom():
    assert cut.layers(70.4, 69.98, 0.05) == pytest.approx(
        [70.35, 70.3, 70.25, 70.2, 70.15, 70.1, 70.05, 70.0, 69.98])
    with pytest.raises(ValueError):
        cut.layers(70.4, 70.0, 0.0)


def test_each_layer_is_worked_in_with_a_cross_then_the_tool_lifts():
    moves = cut.plan((10.0, 20.0), MEMBRANE)
    first = moves[:9]
    assert [c for m in first for c in (m.x, m.y)] == pytest.approx(
        [10.0, 20.0, 9.98, 20.0, 10.0, 20.0, 10.02, 20.0,
         10.0, 20.0, 10.0, 19.98, 10.0, 20.0, 10.0, 20.02, 10.0, 20.0])
    assert [m.z for m in first] == pytest.approx([70.35] * 9)
    # Never down past the press, never up at a layer.
    zs = [m.z for m in moves[:-1]]
    assert min(zs) == pytest.approx(69.98)
    assert zs == sorted(zs, reverse=True)
    assert moves[-1].z == pytest.approx(69.98 + 0.2)
    assert {m.speed for m in moves} == {0.5}
    assert len(moves) == 9 * 9 + 1


def test_no_wiggle_is_straight_down():
    moves = cut.plan((10.0, 20.0), MEMBRANE, cut.Settings(wiggle_mm=0.0))
    assert {(m.x, m.y) for m in moves} == {(10.0, 20.0)}


def test_the_tool_slows_to_the_slices_top_then_cuts(rig):
    reached = rig.cut_free((100.0, 120.0), cancel=threading.Event())
    moves = slow_moves(rig)
    # Down to the slice's top: 5 mm over it at 5 mm/s, the last 1 at 1.
    # (The mock's pose is read back a little off: the way down keeps it.)
    assert moves[0][0] == pytest.approx((100.0, 120.0, MEMBRANE + 1.4),
                                        abs=0.01)
    assert moves[1][0] == pytest.approx((100.0, 120.0, MEMBRANE + 0.4),
                                        abs=0.01)
    assert [moves[0][1], moves[1][1]] == [5.0, 1.0]
    assert {speed for _target, speed in moves[2:]} == {0.5}
    assert min(target[2] for target, _speed in moves) == pytest.approx(69.98)
    assert reached.pose[2] == pytest.approx(69.98 + 0.2, abs=0.01)
    assert reached.said == "Cut down to Z 69.98, raised 0.2 mm."


def test_stopped_the_tool_goes_up(rig):
    stop = threading.Event()
    stop.set()
    with pytest.raises(SliceRefused, match="Stopped"):
        rig.cut_free((100.0, 120.0), cancel=stop)
    assert rig.pose()[2] > MEMBRANE + 10


def test_no_cut_without_the_membranes_height(rig):
    rig.state.map_z_mm = None
    with pytest.raises(SliceRefused, match="Calibrate first"):
        rig.cut_free((100.0, 120.0), cancel=threading.Event())


def test_going_to_a_well_slows_near_it(rig):
    definition = rig.definition(PLATE)
    labware_id = rig.labware[str(SLOT)].labware_id
    rig.api.calls.clear()
    reached = rig.to_corner(labware_id, definition, 0, (0.0, 0.0))
    moves = slow_moves(rig)
    assert [speed for _target, speed in moves] == [5.0, 1.0]
    assert moves[-1][0][2] == pytest.approx(reached.pose[2])
    assert np.isclose(moves[0][0][2] - reached.pose[2], 1.0)

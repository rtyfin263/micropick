"""A cut cuboid is dragged up and left to the nearest spot clear of every
cuboid left by the suction's reach, its way and the blades' crossing none,
in the picture; else nowhere, and picking pauses."""

import math
import threading

import numpy as np
import pytest

from micropick.slices import drag
from micropick.slices.grid import Cell
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState

MM_PER_PX = 0.004
PITCH = 100.0                        # 0.4 mm cuboids
SIZE = (1600, 1200)


def cell(row, col, x0=200.0, y0=150.0):
    x, y = x0 + col * PITCH, y0 + row * PITCH
    return Cell(row, col, ((x, y), (x + PITCH, y), (x + PITCH, y + PITCH),
                           (x, y + PITCH)))


def choose(target, left, **settings):
    return drag.choose(target, left, SIZE, MM_PER_PX, 0.4,
                       drag.Settings(**settings))


def test_alone_it_goes_a_short_way_up_and_left():
    found = choose(cell(5, 5), [])
    dx, dy = found.shift
    assert dx < 0 and dy < 0 and dx == pytest.approx(dy)
    assert found.distance_mm == pytest.approx(0.05)
    assert found.start == (800.0, 750.0)          # the bottom right corner


def test_with_cuboids_right_and_below_it_goes_out_of_their_reach():
    target = cell(5, 5)
    left = [cell(r, c) for r in range(5, 9) for c in range(5, 10)
            if (r, c) != (5, 5)]
    left += [cell(r, c) for r in range(6, 9) for c in range(5)]
    # The row below 0.2 mm under its middle: 1.0 mm up at least, and left
    # of the one at its right, within the 1.5 mm a drag goes.
    found = choose(target, left)
    dx, dy = found.shift
    assert dx < 0 and dy < 0
    spot = np.mean(target.corners, axis=0) + found.shift
    # The middle 1.2 mm from every cuboid left, and no farther than needed.
    near = min(math.dist(spot, p) for c in left for p in c.corners)
    assert near * MM_PER_PX >= 1.2 - 0.01
    assert 1.0 < found.distance_mm <= 1.5
    # A reach of 1.5 mm would need more than 1.5 mm of drag.
    assert isinstance(choose(target, left, reach_mm=1.5), str)
    assert 1.5 < choose(target, left, reach_mm=1.5, max_mm=2.0).distance_mm


def test_cuboids_up_and_left_leave_nowhere():
    target = cell(5, 5)
    left = [cell(r, c) for r in range(9) for c in range(10)
            if (r, c) not in ((5, 5), (4, 5), (5, 4))]
    found = choose(target, left)
    assert isinstance(found, str) and "No spot within" in found


def test_the_blades_may_not_cross_a_cuboid_on_the_way():
    # Two cells to the left on the same row: the across blade, 1 mm long,
    # would go up through it.
    target = cell(5, 5)
    blocked = choose(target, [cell(5, 3)], reach_mm=0.0)
    assert isinstance(blocked, str)
    short = choose(target, [cell(5, 3)], reach_mm=0.0, blade_mm=0.1)
    assert not isinstance(short, str)


def test_by_the_pictures_edge_there_is_nowhere():
    found = choose(cell(0, 0, x0=0.0, y0=0.0), [])
    assert isinstance(found, str)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    connected.register_manual_tip(51.83)
    connected.state.map_z_mm = 70.0
    return connected


def test_a_drag_starts_where_the_cut_left_the_tool(rig):
    with pytest.raises(SliceRefused, match="Cut first"):
        rig.drag_out((99.0, 119.0))
    rig.cut_free((100.0, 120.0), cancel=threading.Event())
    x, y, z = rig.cut_at
    with pytest.raises(SliceRefused, match="at most"):
        rig.drag_out((x - 2.0, y - 2.0))
    reached = rig.drag_out((x - 1.0, y - 1.0))
    assert reached.pose == pytest.approx((x - 1.0, y - 1.0, z), abs=0.01)
    assert ("move_with_speed",) == rig.api.calls[-1][:1]
    assert rig.api.calls[-1][2] == 0.2
    assert rig.cut_at is None
    with pytest.raises(SliceRefused, match="Cut first"):
        rig.drag_out((x - 1.5, y - 1.0))


def test_the_way_starts_left_and_up_in_turn_then_goes_straight():
    # The operator (2026-12-28): pushed one way only a cuboid still held
    # was feared to be pulled out of shape; the blades push in turn first.
    left, up = (-1.0, 0.0), (0.0, -1.0)
    path = drag.zigzag((-100.0, -60.0), left, up, 10.0, 50.0)
    steps = np.diff([(0.0, 0.0), *path], axis=0)
    assert [tuple(s) for s in steps[:5]] == [(-10, 0), (0, -10), (-10, 0),
                                             (0, -10), (-10, 0)]
    assert path[-1] == (-100.0, -60.0)
    assert len(path) == 6                       # the staircase, then straight


def test_the_staircase_takes_no_more_of_a_way_than_the_drag_has():
    left, up = (-1.0, 0.0), (0.0, -1.0)
    path = drag.zigzag((-30.0, -5.0), left, up, 10.0, 100.0)
    assert all(-30.0 - 1e-9 <= x <= 0 and -5.0 - 1e-9 <= y <= 0
               for x, y in path)
    assert path[-1] == (-30.0, -5.0)
    assert drag.zigzag((-30.0, -5.0), left, up, 10.0, 0.0) == [(-30.0, -5.0)]


def test_a_chosen_drag_carries_its_staircase():
    found = choose(cell(5, 5), [], zigzag_mm=0.04, zigzag_step_mm=0.01)
    assert found.path[-1] == found.shift
    assert len(found.path) > 2


def test_the_rig_goes_through_the_staircase(rig):
    rig.cut_free((100.0, 120.0), cancel=threading.Event())
    x, y, z = rig.cut_at
    via = ((x - 0.05, y), (x - 0.05, y - 0.05))
    before = len(rig.api.calls)
    reached = rig.drag_out((x - 0.5, y - 0.5), via=via)
    moves = [c for c in rig.api.calls[before:] if c[0] == "move_with_speed"]
    assert len(moves) == 3
    assert reached.pose == pytest.approx((x - 0.5, y - 0.5, z), abs=0.01)

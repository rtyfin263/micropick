"""A plate as put down: its first and last well centered by hand give its
shift and turn, every well is reached through them, and the filling goes on
from where it was when the plate is put back."""

import math

import numpy as np
import pytest

from micropick.slices import plate
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState

PLATE = "corning_96_wellplate_360ul_flat"
SLOT = 5


def turned(point, deg, shift):
    a = math.radians(deg)
    rotation = np.array(((math.cos(a), -math.sin(a)),
                         (math.sin(a), math.cos(a))))
    return rotation @ np.asarray(point, dtype=float) + np.asarray(shift)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    connected.load(PLATE, SLOT)
    connected.register_manual_tip(51.83)
    return connected


def test_two_corners_give_the_turn_and_the_shift(rig):
    definition = rig.definition(PLATE)
    first, last = plate.corners(definition)
    assert (first, last) == ("A1", "H12")
    n0 = plate.nominal(definition, SLOT, first)
    n1 = plate.nominal(definition, SLOT, last)
    found = plate.fit(n0, (*turned(n0, 0.4, (1.2, -0.7)), 70.0),
                      n1, (*turned(n1, 0.4, (1.2, -0.7)), 70.2))
    assert found.turn_deg == pytest.approx(0.4)
    assert found.rim_z == pytest.approx(70.1)
    middle = plate.nominal(definition, SLOT, "D6")
    assert plate.target(found, middle) == pytest.approx(
        turned(middle, 0.4, (1.2, -0.7)))


def test_corners_not_the_drawings_distance_apart_are_refused(rig):
    definition = rig.definition(PLATE)
    n0 = plate.nominal(definition, SLOT, "A1")
    n1 = plate.nominal(definition, SLOT, "H12")
    with pytest.raises(ValueError, match="center them again"):
        plate.fit(n0, (*n0, 70.0), n1, (*(n1 + (0.5, 0.0)), 70.0))


def test_the_plate_is_aligned_by_hand_and_every_well_reached(rig):
    definition = rig.definition(PLATE)
    with pytest.raises(SliceRefused, match="Align the plate first"):
        rig.to_aligned_well(SLOT, definition, "A1", 2.0)
    for which, well in enumerate(("A1", "H12")):
        labware_id = rig.labware[str(SLOT)].labware_id
        said = rig.to_corner(labware_id, definition, which, (0.0, 0.0)).said
        assert said == f"Over {well}. Center the holder over it."
        # The holder centered by hand: the plate 0.3° turned, 0.8 mm off.
        xy = turned(plate.nominal(definition, SLOT, well), 0.3, (0.8, 0.5))
        rig.api._pos = np.array((*xy, 75.0))
        said = rig.mark_corner(SLOT, definition, which).said
    assert said == "Plate aligned: turned +0.30°."
    reached = rig.to_aligned_well(SLOT, definition, "C4", 2.0)
    wanted = turned(plate.nominal(definition, SLOT, "C4"), 0.3, (0.8, 0.5))
    assert reached.pose[:2] == pytest.approx(tuple(wanted), abs=0.01)
    assert reached.pose[2] == pytest.approx(77.0, abs=0.01)


def test_a1_centered_learns_the_holder_offset_for_next_time(rig):
    """No axis measured: A1 centered by hand gives the holder's X and Y
    from the axis, which Tool to A1 adds the next time."""
    definition = rig.definition(PLATE)
    a1 = plate.nominal(definition, SLOT, "A1")
    rig.state.well_offset = (0.0, 0.0, 2.0)
    rig.api._pos = np.array((*(a1 + (3.1, -1.4)), 75.0))
    rig.mark_corner(SLOT, definition, 0)
    assert rig.state.well_offset == pytest.approx((3.1, -1.4, 2.0))


def test_a_wrong_second_corner_is_forgotten(rig):
    definition = rig.definition(PLATE)
    rig.api._pos = np.array((*plate.nominal(definition, SLOT, "A1"), 75.0))
    rig.mark_corner(SLOT, definition, 0)
    # Centered over G12, not H12: 9 mm short.
    rig.api._pos = np.array((*plate.nominal(definition, SLOT, "G12"), 75.0))
    with pytest.raises(SliceRefused, match="center them again"):
        rig.mark_corner(SLOT, definition, 1)
    held = rig.placement(SLOT, definition)
    assert held.first_pose is not None and held.last_pose is None
    assert rig.plate_fit(SLOT, definition) is None


def test_the_filling_goes_on_and_a_plate_put_back_asks_alignment(rig):
    definition = rig.definition(PLATE)
    held = rig.placement(SLOT, definition)
    assert held.next_well == "A1"
    assert rig.well_filled(SLOT, definition, "A1") == "Next well: B1."
    assert rig.well_filled(SLOT, definition, "C7") == ""     # not the next
    for which, well in enumerate(("A1", "H12")):
        rig.api._pos = np.array((*plate.nominal(definition, SLOT, well), 75))
        rig.mark_corner(SLOT, definition, which)
    assert rig.plate_fit(SLOT, definition) is not None
    rig.replace_plate(SLOT, definition, "B1")      # out to look, back in
    assert rig.plate_fit(SLOT, definition) is None
    assert rig.placement(SLOT, definition).next_well == "B1"

    rig.replace_plate(SLOT, definition, "H12")
    assert rig.well_filled(SLOT, definition, "H12") == (
        "The plate is full. Replace it.")
    assert rig.placement(SLOT, definition).full


def test_another_plate_in_the_slot_starts_over(rig):
    definition = rig.definition(PLATE)
    rig.well_filled(SLOT, definition, "A1")
    rig.unload(SLOT)
    rig.load(PLATE, SLOT)
    assert rig.placement(SLOT, definition).next_well == "A1"


def test_tool_to_a1_goes_across_at_the_travel_height_then_straight_down(
        rig, monkeypatch):
    """The robot's arc with the tool's length goes out of bounds in Z
    (FailedToPlanMoveError on the bench): over the well at the travel height
    first, then the robot's move to the well straight down."""
    definition = rig.definition(PLATE)
    labware_id = rig.labware[str(SLOT)].labware_id
    asked = []
    to_well = rig.api.move_to_well

    def move_to_well(*args, **kwargs):
        asked.append((tuple(rig.api._pos), kwargs))
        return to_well(*args, **kwargs)

    monkeypatch.setattr(rig.api, "move_to_well", move_to_well)
    rig.to_corner(labware_id, definition, 0, (-1.9, 0.7))
    (pose, kwargs), = asked
    over = plate.nominal(definition, SLOT, "A1") + (-1.9, 0.7)
    assert pose[:2] == pytest.approx(tuple(over), abs=0.01)
    assert pose[2] == pytest.approx(rig.motion.travel_z, abs=0.01)
    assert kwargs["force_direct"] is True
    assert kwargs["offset"][2] == pytest.approx(plate.APPROACH_MM + 5.0)

"""Picked up again from the washing plate through the lower camera's map,
then into the plate's next well as it lies, the well filled and the
deposit written."""

import threading

import numpy as np
import pytest

from micropick.slices import plate, records
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState

PLATE = "corning_96_wellplate_360ul_flat"
SLOT = 5
LOWER = ((0.01, 0.0, 180.0), (0.0, 0.01, 100.0))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    state = SliceState(deck={}, lower_device="Lower", lower_camera_slot=3,
                       lower_camera_surface_mm=70.0, slice_name="S7",
                       slice_before="S6", slice_after="S8")
    state.lower_matrix = [list(row) for row in LOWER]
    state.lower_map_device = "Lower"
    state.lower_map_resolution = (4000, 3000)
    connected = Rig(state, api=mock_robot(), mock=True)
    connected.new_session()
    connected.load(PLATE, SLOT)
    connected.register_manual_tip(51.83)
    return connected


def slow_downs(rig):
    return [call[1] for call in rig.api.calls if call[0] == "move_with_speed"
            and call[2] == 1.0]


def test_picked_up_again_where_double_clicked(rig):
    reached = rig.repick(1000.0, 500.0, cancel=threading.Event())
    assert slow_downs(rig)[-1] == pytest.approx((190.0, 105.0, 70.5),
                                                abs=0.01)
    assert rig.state.in_tip_ul == pytest.approx(5.0)
    assert reached.pose[2] > 70.5                       # raised after
    assert "washing plate" in reached.said


def test_into_the_next_well_only_on_a_plate_aligned(rig):
    definition = rig.definition(PLATE)
    with pytest.raises(SliceRefused, match="empty"):
        rig.deposit(SLOT, definition, "Plate", "R3C4",
                    cancel=threading.Event())
    rig.aspirate(5.0, 10.0)
    with pytest.raises(SliceRefused, match="Align the plate"):
        rig.deposit(SLOT, definition, "Plate", "R3C4",
                    cancel=threading.Event())
    for which, well in enumerate(("A1", "H12")):
        rig.api._pos = np.array((*plate.nominal(definition, SLOT, well), 75))
        rig.mark_corner(SLOT, definition, which)
    rim = rig.plate_fit(SLOT, definition).rim_z
    reached = rig.deposit(SLOT, definition, "Plate", "R3C4",
                          cancel=threading.Event())
    assert reached.said == "R3C4 into A1. Next well: B1."
    down = slow_downs(rig)[-1]
    assert down[2] == pytest.approx(rim - 1.0, abs=0.01)   # under the rim
    assert down[:2] == pytest.approx(plate.nominal(definition, SLOT, "A1"),
                                     abs=0.01)
    assert rig.state.in_tip_ul == 0.0
    assert rig.placement(SLOT, definition).next_well == "B1"
    written = records.read()
    assert len(written) == 1
    row = written[0]
    assert (row.slice, row.slice_before, row.slice_after, row.cell, row.slot,
            row.well) == ("S7", "S6", "S8", "R3C4", SLOT, "A1")
    assert row.photo.startswith("well_5_A1_S7_R3C4_")
    assert rig.last_deposit == row


def test_the_upper_camera_offset_takes_it_over_the_well(rig):
    definition = rig.definition(PLATE)
    with pytest.raises(SliceRefused, match="Align the plate"):
        rig.mark_upper_offset(SLOT, definition)
    for which, well in enumerate(("A1", "H12")):
        rig.api._pos = np.array((*plate.nominal(definition, SLOT, well), 75))
        rig.mark_corner(SLOT, definition, which)
    with pytest.raises(SliceRefused, match="offset first"):
        rig.to_photo(SLOT, definition, "C3")
    a1 = plate.nominal(definition, SLOT, "A1")
    rig.api._pos = np.array((a1[0] + 20.0, a1[1] - 35.0, 120.0))
    said = rig.mark_upper_offset(SLOT, definition).said
    assert rig.state.upper_offset_mm == pytest.approx((20.0, -35.0))
    assert "X +20.00, Y -35.00" in said
    reached = rig.to_photo(SLOT, definition, "C3")
    c3 = plate.nominal(definition, SLOT, "C3")
    assert reached.pose[:2] == pytest.approx((c3[0] + 20.0, c3[1] - 35.0),
                                             abs=0.01)

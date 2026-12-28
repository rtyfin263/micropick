"""The manual tip: put on by hand, told to the robot by a pickUpTip in the
air, where the head already is."""

import numpy as np
import pytest

from micropick.slices import manual_tip
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState


def test_the_rack_carries_its_tip_length_in_its_name():
    rack = manual_tip.definition(59.3)
    assert rack.is_tiprack
    assert rack.wells[0] == manual_tip.WELL
    assert rack.data["parameters"]["tipLength"] == 59.3
    again = manual_tip.definition_of(rack.load_name)
    assert again.data == rack.data


def test_the_rack_is_as_dense_as_an_sbs_96_one():
    # The robot records a pick-up's used tips only for such a rack: with A1
    # alone its pickUpTip was never finished (the bench, 2026-12-28).
    rack = manual_tip.definition(55.07)
    wells = rack.data["wells"]
    assert len(wells) == 96
    assert rack.data["parameters"]["format"] == "96Standard"
    assert wells["A2"]["x"] - wells["A1"]["x"] == pytest.approx(9.0)
    assert wells["A1"]["y"] - wells["B1"]["y"] == pytest.approx(9.0)
    assert wells["H12"]["x"] == pytest.approx(113.38)
    assert wells["H12"]["y"] == pytest.approx(11.24)
    assert rack.data["ordering"][0][0] == "A1"
    assert rack.data["ordering"][0][7] == "H1"
    # Version 1, the only one the robot wrapper loads; named apart from
    # the one-well rack a robot session may still hold.
    assert rack.version == rack.data["version"] == 1
    assert rack.load_name == "micropick_manual_tip96_5507"
    assert manual_tip.is_manual("micropick_manual_tip_5507")
    assert manual_tip.definition_of("micropick_manual_tip_5507") is None


def test_another_load_name_is_no_manual_rack():
    assert manual_tip.definition_of("opentrons_96_tiprack_300ul") is None
    assert manual_tip.definition_of(manual_tip.PREFIX + "x") is None


def test_the_rack_is_made_at_the_length_plus_the_overlap():
    assert manual_tip.rack_tip_length(51.83, 7.47) == 59.3


def test_the_offset_puts_the_nozzle_where_it_is():
    nozzle = (300.0, 140.0, 180.0)
    platform = (0.0, 0.0, 64.2)
    offset = manual_tip.pick_up_offset(nozzle, 11, platform)
    assert np.allclose(manual_tip.well_top(11, platform) + offset, nozzle)


def test_slot_11s_first_tip_is_where_the_300ul_racks_is():
    # Slot 11: x 132.5, y 271.5, A1 at (14.38, 74.24), its top 64.49 up.
    assert np.allclose(manual_tip.well_top(11), (146.88, 345.74, 64.49))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    return connected


def test_a_manual_tip_is_told_where_the_head_is(rig):
    before = rig.pose()
    rig.register_manual_tip(60.0)
    assert rig.tip.attached is True
    assert rig.tip.length == pytest.approx(60.0)
    after = rig.pose()
    # Straight up, no move across the deck.
    assert after[:2] == pytest.approx(before[:2], abs=0.01)
    assert after[2] >= before[2] - 0.01
    assert rig.state.manual_tip_length_mm == 60.0
    entry = rig.labware[str(rig.state.manual_tip_slot)]
    assert manual_tip.is_manual(entry.load_name)
    # Not something a new robot session loads.
    assert str(rig.state.manual_tip_slot) not in rig.state.deck


def test_a_tip_already_on_is_not_told_again(rig):
    rig.register_manual_tip(60.0)
    with pytest.raises(SliceRefused, match="already on"):
        rig.register_manual_tip(60.0)


def test_a_length_out_of_range_is_refused(rig):
    with pytest.raises(SliceRefused, match="tip length"):
        rig.register_manual_tip(500.0)
    assert rig.tip.attached is not True


def test_ejected_it_can_be_told_again(rig):
    rig.register_manual_tip(60.0)
    rig.drop_in_place()
    assert rig.tip.attached is False
    rig.register_manual_tip(55.0)
    assert rig.tip.length == pytest.approx(55.0)


def test_the_robots_own_length_is_said_and_kept_for_next_time(rig,
                                                              monkeypatch):
    """The robot's overlap differs from ours: what it holds is said, and the
    overlap it used is the next time's."""
    monkeypatch.setattr(rig, "_nominal_length",
                        lambda load_name: 59.3 - 9.7)
    said = rig.register_manual_tip(51.83).said
    assert "49.60" in said and "51.83" in said
    assert rig.state.manual_tip_overlap_mm == pytest.approx(9.7)
    assert manual_tip.rack_tip_length(
        51.83, rig.state.manual_tip_overlap_mm) == pytest.approx(61.53)


def test_the_press_is_the_pipettes_deepest_and_a_margin():
    fields = {"pickUpDistance": {"value": None, "default": 17.0},
              "pickUpIncrement": {"value": 1.0},
              "pickUpPresses": {"value": 3}}
    assert manual_tip.press_mm(fields) == pytest.approx(
        17.0 + 2 * 1.0 + manual_tip.PRESS_MARGIN_MM)


@pytest.mark.parametrize("fields", [None, {}, {"pickUpDistance": {}},
                                    {"pickUpDistance": {"value": 400}}])
def test_settings_not_read_take_the_deep_press(fields):
    assert manual_tip.press_mm(fields) == manual_tip.PRESS_FALLBACK_MM


def test_the_press_is_made_where_the_head_stands(rig):
    """A (2026-12-28): no move up first; the pick-up from its own well,
    reached straight, at the nozzle where it is."""
    rig.api.move_to_coordinates((60.0, 45.0, 120.0), force_direct=True)
    rig.register_manual_tip(60.0)
    assert any(call[0] == "move_to_well" for call in rig.api.calls)
    nozzle = (np.asarray(manual_tip.well_top(rig.state.manual_tip_slot))
              + np.asarray(rig.api.well_offset))
    assert nozzle == pytest.approx((60.0, 45.0, 120.0), abs=0.01)


def test_near_the_top_the_head_comes_down_first(rig, monkeypatch):
    """A tip command at the top was never finished by the robot. (The
    mock refuses the real top, so "near" is made wider here.)"""
    from micropick.slices import rig as rig_module
    top = rig.motion.envelope.z[1]
    monkeypatch.setattr(rig_module, "TIP_COMMAND_UNDER_TOP_MM", top - 110.0)
    rig.api.move_to_coordinates((60.0, 45.0, 130.0), force_direct=True)
    rig.register_manual_tip(60.0)
    nozzle = (np.asarray(manual_tip.well_top(rig.state.manual_tip_slot))
              + np.asarray(rig.api.well_offset))
    assert nozzle[2] == pytest.approx(110.0, abs=0.01)


def test_a_press_into_what_is_under_the_tool_is_refused(rig):
    # The tool's end 10 mm over the deck: a 20 mm press would hit it.
    rig.api.move_to_coordinates((60.0, 45.0, 70.0), force_direct=True)
    with pytest.raises(SliceRefused, match="raise the tool 10 mm first"):
        rig.register_manual_tip(60.0)
    assert rig.tip.attached is False


def test_a_drop_in_place_near_the_top_comes_down_first(rig, monkeypatch):
    from micropick.slices import rig as rig_module
    rig.register_manual_tip(60.0)
    top = rig.motion.envelope.z[1]                 # the tool's end's
    monkeypatch.setattr(rig_module, "TIP_COMMAND_UNDER_TOP_MM", top - 40.0)
    rig.api.move_to_coordinates((60.0, 45.0, 60.0), force_direct=True)
    rig.drop_in_place()
    assert rig.pose()[2] == pytest.approx(40.0, abs=0.01)
    assert rig.tip.attached is False

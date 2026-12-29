"""Slice picking's deck: each slot the microscope, the lower camera, a
labware or nothing, on a platform or not, one platform height for all."""

import shutil
from pathlib import Path

import pytest

from micropick.slices import deck
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.store import SliceState, load_state

# A local definition (`labware/`): stock ones need opentrons-shared-data.
PLATE = "greiner_1536_wellplate_12.6ul"
DEFINITION = (Path(__file__).resolve().parents[2] / "labware"
              / "greiner_1536_wellplate_12_6ul.json")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    (tmp_path / "labware").mkdir()
    shutil.copy(DEFINITION, tmp_path / "labware")
    rig = Rig(SliceState(deck={"5": PLATE}, platform_slots=[]),
              api=mock_robot(), mock=True)
    rig.new_session()
    return rig


def test_a_new_session_loads_the_deck_with_no_problem(rig):
    assert rig.labware["5"].load_name == PLATE
    assert rig.deck_problems() == []
    assert deck.contents(rig.state, 5) == PLATE
    assert deck.contents(rig.state, 2) == ""


def test_a_labware_the_robot_refuses_leaves_home_done(rig, monkeypatch):
    # The wrapper asserts on a refused load; Home still homes, loads the
    # rest and names the slot, the robot's reason in the log (2026-12-28).
    from micropick.hardware import labware

    real = labware.load_labware

    def refuse_slot_5(api, load_name, slot, **kwargs):
        if slot == 5:
            raise AssertionError("Error loading labware...")
        return real(api, load_name, slot, **kwargs)

    monkeypatch.setattr(labware, "load_labware", refuse_slot_5)
    rig.api.create_run()                 # the mock robot restarted: empty
    reached = rig.new_session()
    assert "Not loaded: slot 5" in reached.said
    assert "5" not in rig.labware
    assert rig.state.deck["5"] == PLATE


def test_the_microscope_takes_the_plate_off_its_slot(rig):
    rig.set_slot(5, "microscope", False)
    assert rig.state.microscope_slot == 5
    assert "5" not in rig.state.deck
    assert "5" not in rig.labware
    assert deck.contents(rig.state, 5) == "microscope"
    assert rig.deck_problems() == []


def test_a_device_moves_and_one_slot_holds_one_thing(rig):
    rig.set_slot(2, "microscope", False)
    rig.set_slot(6, "microscope", False)
    assert rig.state.microscope_slot == 6
    rig.set_slot(6, "lower_camera", False)
    assert rig.state.lower_camera_slot == 6
    assert rig.state.microscope_slot is None
    rig.set_slot(6, PLATE, False)
    assert rig.state.lower_camera_slot is None
    assert rig.labware["6"].load_name == PLATE
    rig.set_slot(6, "", False)
    assert deck.contents(rig.state, 6) == ""
    assert "6" not in rig.labware


def test_a_platform_per_slot_and_its_height_on_the_labware(rig):
    rig.set_slot(5, PLATE, True)
    assert rig.state.platform_slots == [5]
    assert rig.labware["5"].offset[2] == pytest.approx(64.2)
    rig.set_heights(70.0, 80.0, 60.0)
    assert rig.labware["5"].offset[2] == pytest.approx(70.0)
    rig.set_slot(5, PLATE, False)
    assert rig.state.platform_slots == []
    assert rig.deck_problems() == []


def test_the_heights_are_kept_in_slices_json(rig):
    rig.set_slot(4, "microscope", True)
    rig.set_heights(64.2, 81.5, 59.25)
    kept = load_state()
    assert kept.microscope_slot == 4
    assert kept.platform_slots == [4]
    assert kept.microscope_surface_mm == 81.5
    assert kept.lower_camera_surface_mm == 59.25


def test_the_trash_takes_nothing(rig):
    with pytest.raises(SliceRefused):
        rig.set_slot(12, "microscope", False)


def test_a_labware_not_loaded_is_a_problem(rig):
    rig.state.deck["8"] = PLATE
    assert rig.deck_problems() == [f"Slot 8: {PLATE} is not loaded."]


def test_the_manual_tips_rack_over_a_labware_is_no_problem(rig):
    rig.state.deck["11"] = PLATE             # as an old file could have it
    rig.register_manual_tip(51.83)
    assert rig.labware["11"].load_name != PLATE
    assert rig.deck_problems() == []


def test_a_labware_where_a_device_stands_is_a_problem(rig):
    rig.state.microscope_slot = 5            # as an old file could have it
    problems = rig.deck_problems()
    assert problems == [f"Slot 5 holds both the microscope and {PLATE}."]


def test_the_microscope_is_refused_in_slot_3(rig):
    # The upper camera over a microscope there takes the head into the
    # robot's edge (the bench, 2026-12-28).
    with pytest.raises(SliceRefused, match="Slot 3 takes no microscope"):
        rig.set_slot(3, deck.MICROSCOPE, False)
    assert rig.state.microscope_slot is None
    rig.set_slot(3, deck.LOWER_CAMERA, False)
    assert rig.state.lower_camera_slot == 3
    # one placed there before is a problem of the deck
    rig.state.microscope_slot = 3
    assert any("Slot 3 takes no microscope" in problem
               for problem in rig.deck_problems())

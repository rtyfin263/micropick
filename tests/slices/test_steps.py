"""Slice picking's steps are judged on the facts each time, and the robot's
address is the main program's settings.json."""

import json

import pytest

from micropick.slices import address
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig, SliceRefused
from micropick.slices.steps import (ASIDE, SETUP, STEPS, Facts, first_open,
                                    stage_of, state)
from micropick.slices.store import SliceState


def test_not_connected_opens_on_connect_and_the_rest_need_it():
    facts = Facts()
    assert first_open(facts) == "connect"
    for step in ("deck", "tip", "heights", "slice", "plate", "picking"):
        need = state(step, facts)
        assert need.need == "Connect the robot first."
        assert need.need_step == "connect"
    assert state("connect", facts).need == ""


def test_connected_without_the_microscope_opens_on_the_deck():
    facts = Facts(connected=True, tip_on=False)
    assert state("connect", facts).done
    deck = state("deck", facts)
    assert not deck.done
    assert deck.todo == "Put the microscope on the deck."
    assert first_open(facts) == "deck"


def test_the_deck_is_done_with_the_microscope_and_no_problem():
    placed = Facts(connected=True, tip_on=False, microscope_placed=True)
    assert state("deck", placed).done
    assert first_open(placed) == "tip"
    problem = "Slot 5: corning_96_wellplate_360ul_flat is not loaded."
    wrong = Facts(connected=True, microscope_placed=True,
                  deck_problem=problem)
    assert not state("deck", wrong).done
    assert state("deck", wrong).todo == problem


def test_the_tip_is_done_only_on_and_with_the_microscope_calibrated():
    assert not state("tip", Facts(connected=True, tip_on=True)).done
    assert not state("tip", Facts(connected=True, calibrated=True)).done
    assert state("tip", Facts(connected=True, tip_on=True,
                              calibrated=True)).done


def test_setup_then_the_plate_then_the_slice_then_picking():
    # The plate before the slice: a slice is worked on at once once cut
    # (the operator, 2026-12-28). Picking is never done.
    tool = Facts(connected=True, tip_on=True, calibrated=True,
                 microscope_placed=True)
    assert first_open(tool) == "plate"
    aligned = Facts(connected=True, tip_on=True, calibrated=True,
                    microscope_placed=True, plate_aligned=True)
    assert state("plate", aligned).done
    assert first_open(aligned) == "slice"
    assert state("slice", aligned).todo.startswith("Take the first overview")
    picking = state("picking", aligned)
    assert picking.need == "Number the slice first."
    assert picking.need_step == "slice"
    numbered = Facts(connected=True, tip_on=True, calibrated=True,
                     microscope_placed=True, numbered=True)
    assert state("picking", numbered).need == "Align the plate first."
    both = Facts(connected=True, tip_on=True, calibrated=True,
                 microscope_placed=True, numbered=True,
                 plate_aligned=True)
    assert not state("picking", both).done
    assert first_open(both) == STEPS[-1] == "picking"
    for step in ASIDE:
        assert state(step, both).need == ""
        assert state(step, numbered).need == "Align the plate first."
    # Manual, from any page, needs only the robot.
    assert state("manual", Facts(connected=True)).need == ""
    assert state("manual", Facts()).need == "Connect the robot first."


def test_each_page_is_under_its_stage():
    assert [stage_of(step) for step in SETUP] == ["setup"] * 4
    assert stage_of("plate") == "plate"
    assert stage_of("slice") == "slice"
    assert stage_of("picking") == stage_of("dish") == "picking"
    assert stage_of("manual") == "manual"                  # its own tab


def test_heights_want_the_tool_and_are_skipped_on_opening():
    facts = Facts(connected=True, tip_on=False, calibrated=True,
                  microscope_placed=True)
    heights = state("heights", facts)
    assert heights.need == "Put the tool on first."
    assert heights.need_step == "tip"
    on = Facts(connected=True, tip_on=True, calibrated=True,
               microscope_placed=True)
    assert not state("heights", on).done
    assert first_open(on) == "plate"           # optional: never opened on
    measured = Facts(connected=True, tip_on=True, surfaces_measured=True)
    assert state("heights", measured).done


def test_every_placed_surface_measured():
    from datetime import datetime, timezone

    from micropick.slices import surface

    state_ = SliceState(deck={})
    assert not surface.all_measured(state_)          # nothing placed
    state_.microscope_slot, state_.lower_camera_slot = 8, 2
    state_.microscope_surface_at = datetime.now(timezone.utc)
    assert not surface.all_measured(state_)
    state_.lower_camera_surface_at = datetime.now(timezone.utc)
    assert surface.all_measured(state_)
    assert surface.big_change(state_, "microscope", 91.0 + 3.5)
    assert not surface.big_change(state_, "microscope", 91.0 + 2.5)


def test_over_the_microscope_is_the_pictures_middle():
    from micropick.core.deck import slot_center
    from micropick.slices import surface
    from micropick.slices.calibration import PixelToRobot

    state_ = SliceState(deck={}, microscope_slot=8, lower_camera_slot=2)
    pixel_map = PixelToRobot(((0.004, 0.0, 290.0), (0.0, -0.004, 140.0)))
    assert surface.over(state_, "microscope", pixel_map, (1600, 1200)) == (
        pytest.approx(293.2), pytest.approx(137.6))
    assert surface.over(state_, "microscope") == slot_center(8)
    # the bench's lower camera pose lies in slot 9, not in slot 2
    assert surface.over(state_, "lower_camera", pixel_map,
                        (1600, 1200)) == slot_center(2)


def test_over_the_lower_camera_is_the_pose_stored_in_its_slot():
    from micropick.core.deck import slot_center
    from micropick.slices import surface

    state_ = SliceState(deck={}, microscope_slot=8, lower_camera_slot=9)
    assert surface.over(state_, "lower_camera") == (295.88, 227.74)
    state_.lower_camera_xy_mm = None
    assert surface.over(state_, "lower_camera") == slot_center(9)


def test_a_surface_touched_is_saved_and_a_typed_one_forgets_it(
        tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    rig = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    rig.new_session()
    with pytest.raises(SliceRefused, match="Put the tool on"):
        rig.to_surface("microscope")
    rig.register_manual_tip(51.83)
    with pytest.raises(SliceRefused, match="microscope on the deck"):
        rig.to_surface("microscope")
    rig.place_device("microscope", 8)
    reached = rig.to_surface("microscope")
    assert reached.pose[2] == pytest.approx(91.0 + 10.0, abs=0.01)
    for _ in range(9):
        rig.step_z(-1, 1.0)
    rig.step_z(1, 1.0)
    rig.step_z(-1, 0.5)
    z = rig.pose()[2]
    said = rig.save_surface("microscope").said
    assert said == f"Microscope surface: Z {z:.2f} mm."
    assert rig.state.microscope_surface_mm == pytest.approx(z, abs=0.01)
    assert rig.state.microscope_surface_at is not None
    assert rig.pose()[2] > z                          # raised after
    rig.set_heights(64.2, rig.state.microscope_surface_mm, 64.2)
    assert rig.state.microscope_surface_at is not None    # unchanged: kept
    rig.set_heights(64.2, 70.0, 64.2)
    assert rig.state.microscope_surface_at is None        # typed over


@pytest.mark.parametrize("typed, wanted", [
    ("169.254.10.20", ("169.254.10.20", 31950)),
    ("169.254.10.20:31951", ("169.254.10.20", 31951)),
    (" http://ot2.local:31950/ ", ("ot2.local", 31950)),
])
def test_an_address_as_typed(typed, wanted):
    assert address.parse(typed) == wanted


@pytest.mark.parametrize("typed", ["", "   ", "two words"])
def test_not_an_address(typed):
    with pytest.raises(ValueError):
        address.parse(typed)


def test_the_port_is_shown_only_when_not_the_robots_own():
    assert address.shown("10.0.0.5", 31950) == "10.0.0.5"
    assert address.shown("10.0.0.5", 8080) == "10.0.0.5:8080"
    assert address.shown(None, 31950) == ""


def test_saved_into_settings_json_keeping_the_rest(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    (tmp_path / "settings.json").write_text(json.dumps(
        {"robot_host": "1.1.1.1", "clip_crop": 0.4}), encoding="utf-8")
    address.save("169.254.10.20", 31950)
    saved = json.loads((tmp_path / "settings.json").read_text("utf-8"))
    assert saved["robot_host"] == "169.254.10.20"
    assert saved["robot_port"] == 31950
    assert saved["clip_crop"] == 0.4


def test_a_new_address_forgets_the_robot_session(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    rig = Rig(SliceState(deck={}), api=mock_robot(), host="1.1.1.1")
    rig.ready = True
    rig.set_address("169.254.10.20", 31950)
    assert rig.address == ("169.254.10.20", 31950)
    assert rig.api is None
    assert not rig.ready


def test_the_address_is_not_changed_under_a_job(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    rig = Rig(SliceState(deck={}), api=mock_robot(), host="1.1.1.1")
    lease = rig.lease.claim("jogging")
    try:
        with pytest.raises(SliceRefused):
            rig.set_address("169.254.10.20", 31950)
    finally:
        lease.release()
    assert rig.address == ("1.1.1.1", 31950)

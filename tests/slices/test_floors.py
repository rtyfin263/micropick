"""A jog step stops under a device's surface, never the deck under the
microscope: 1 mm under a surface measured, 2 mm under one typed."""

from datetime import datetime, timezone

import pytest

from micropick.core.deck import SLOT_WIDTH, slot_center
from micropick.slices import deck, surface
from micropick.slices.mock import mock_robot
from micropick.slices.rig import Rig
from micropick.slices.store import SliceState


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    connected = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    connected.new_session()
    connected.register_manual_tip(51.83)
    return connected


def _over(rig, slot, z):
    x, y = slot_center(slot)
    rig.api.move_to_coordinates((x, y, z), min_z_height=1, force_direct=True,
                                verbose=False)


def _down_until_stopped(rig, step=5.0):
    rig.jog.step = step
    for _ in range(60):
        result = rig.jog.move("z", -1)
        if not result.ok or result.reason:
            return result
    raise AssertionError("never stopped")


def test_a_typed_surface_stops_a_jog_2_mm_under_it(rig):
    rig.set_slot(6, deck.MICROSCOPE, False)
    rig.set_heights(0.0, 90.0, 64.2)
    _over(rig, 6, 100.0)
    result = _down_until_stopped(rig)
    assert rig.pose()[2] == pytest.approx(88.0, abs=0.01)
    assert result.reason == "Stopped over the microscope in slot 6."
    assert not rig.jog.move("z", -1).ok
    assert rig.jog.move("z", 1).ok


def test_a_measured_surface_stops_it_1_mm_under(rig):
    rig.set_slot(6, deck.MICROSCOPE, False)
    _over(rig, 6, 95.0)
    rig.jog.step = 0.1
    rig.state.microscope_surface_mm = 92.0
    rig.state.microscope_surface_at = datetime.now(timezone.utc)
    rig._save()                       # as Save surface saves
    assert surface.floor(rig.state, deck.MICROSCOPE) == pytest.approx(91.0)
    _down_until_stopped(rig)
    assert rig.pose()[2] == pytest.approx(91.0, abs=0.01)


def test_the_floor_follows_the_surface_typed(rig):
    rig.set_slot(6, deck.MICROSCOPE, False)
    rig.set_heights(0.0, 70.0, 64.2)
    assert rig.jog.limits.floor(*slot_center(6))[0] == pytest.approx(68.0)
    rig.set_heights(0.0, 80.0, 64.2)
    assert rig.jog.limits.floor(*slot_center(6))[0] == pytest.approx(78.0)


def test_elsewhere_the_deck_is_the_floor(rig):
    rig.set_slot(6, deck.MICROSCOPE, False)
    rig.set_heights(0.0, 90.0, 64.2)
    assert rig.jog.limits.floor(*slot_center(1))[0] == pytest.approx(0.1)


def test_the_lower_camera_has_its_floor_too(rig):
    rig.set_slot(4, deck.LOWER_CAMERA, False)
    rig.set_heights(0.0, 64.2, 75.0)
    floor, what = rig.jog.limits.floor(*slot_center(4))
    assert floor == pytest.approx(73.0)
    assert what == "lower camera in slot 4"


def test_beside_it_below_its_floor_a_step_across_is_refused(rig):
    rig.set_slot(6, deck.MICROSCOPE, False)
    rig.set_heights(0.0, 90.0, 64.2)
    x, y = slot_center(6)
    left = x - SLOT_WIDTH / 2 - 8.0    # 5 mm short of its floor's edge
    rig.api.move_to_coordinates((left, y, 80.0), min_z_height=1,
                                force_direct=True, verbose=False)
    rig.jog.step = 10
    result = rig.jog.move("x", 1)
    assert not result.ok
    assert "in the way" in result.reason


def test_a_calibration_higher_than_the_typed_surface_is_the_surface(rig):
    # The default 64.2 typed, the blade seen sharp at Z 99.5.
    rig.set_slot(6, deck.MICROSCOPE, False)
    rig.state.map_z_mm = 99.5
    rig._save()
    assert surface.reference(rig.state, deck.MICROSCOPE) == (99.5, True)
    assert rig.jog.limits.floor(*slot_center(6))[0] == pytest.approx(98.5)
    rig.to_surface(deck.MICROSCOPE)
    assert rig.pose()[2] == pytest.approx(109.5, abs=0.01)


def test_a_surface_stored_higher_than_the_calibration_stays(rig):
    rig.set_slot(4, deck.LOWER_CAMERA, False)
    rig.set_heights(0.0, 64.2, 80.0)
    rig.state.lower_map_z_mm = 75.0
    assert surface.reference(rig.state, deck.LOWER_CAMERA) == (80.0, False)
    assert surface.floor(rig.state, deck.LOWER_CAMERA) == pytest.approx(78.0)

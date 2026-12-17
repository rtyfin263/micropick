"""Slice picking's window is a row of steps, Connect › Deck › Tip › Work: it
opens on the first not done, a step whose need is not met is dimmed under
its banner, and Next waits for the step to be done."""

import json
import os
import time

import pytest

pytest.importorskip("PySide6", reason="the gui extra is not installed")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                     # noqa: E402

from micropick.slices.mock import mock_robot                   # noqa: E402
from micropick.slices.rig import Rig                           # noqa: E402
from micropick.slices.store import SliceState                  # noqa: E402
from micropick.slices.window import SliceWindow                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _until(app, done, timeout=10.0):
    end = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def _window(app, tmp_path, monkeypatch, *, connected):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    robot = mock_robot()
    rig = Rig(SliceState(deck={}), api=robot, host="1.1.1.1", mock=True)
    if connected:
        rig.new_session()
    else:
        robot.powered = False           # the robot does not answer
    window = SliceWindow(rig)
    _until(app, lambda: window._looking is None and window._opening is None)
    window._refresh()
    return window


def _close(window):
    window._monitor.stop()
    for worker in (window._worker, window._opening, window._looking,
                   window._reading):
        if worker is not None:
            worker.wait(5000)
    if window.camera is not None:
        window.camera.close()
    window.deleteLater()


@pytest.fixture
def unconnected(app, tmp_path, monkeypatch):
    window = _window(app, tmp_path, monkeypatch, connected=False)
    yield window
    _close(window)


@pytest.fixture
def connected(app, tmp_path, monkeypatch):
    window = _window(app, tmp_path, monkeypatch, connected=True)
    yield window
    _close(window)


def test_not_connected_it_opens_on_connect_with_next_gray(unconnected):
    window = unconnected
    assert window.step == "connect"
    assert window.side.currentWidget() is window.pages["connect"]
    assert not window.footer.next.isEnabled()
    assert window.footer.sentence.text() == "Connect the robot."
    assert window.footer.back.isHidden()


def test_a_step_needing_the_robot_is_dimmed_under_its_banner(unconnected):
    window = unconnected
    window.step_bar.chips[1].click()
    assert window.step == "deck"
    banner = window.page_banners["deck"]
    assert not banner.isHidden()
    assert banner.label.text() == "Connect the robot first."
    assert banner.go.text() == "Go to Connect"
    assert not window.page_bodies["deck"].isEnabled()
    banner.go.click()
    assert window.step == "connect"


def test_connected_without_the_microscope_it_opens_on_the_deck(connected):
    window = connected
    assert window.step == "deck"
    chips = window.step_bar.chips
    assert [chip.done for chip in chips] == [True, False, False, False, False]
    assert window.page_banners["deck"].isHidden()
    assert window.page_bodies["deck"].isEnabled()
    assert not window.footer.next.isEnabled()
    assert window.footer.sentence.text() == "Put the microscope on the deck."


def _until_free(app, window, timeout=10.0):
    _until(app, lambda: window._worker is None
           and not window.rig.lease.busy, timeout)


def test_the_microscope_placed_the_deck_is_done(app, connected,
                                                monkeypatch):
    window = connected
    _choose(monkeypatch, "microscope", platform=True)
    window.deck.button(8).click()
    _until_free(app, window)
    window._refresh()
    assert window.state.microscope_slot == 8
    assert 8 in window.state.platform_slots
    tile = window.deck.button(8).tile
    assert tile.name == "Microscope"
    assert tile.note == "On a platform"
    assert window.step_bar.chips[1].done
    assert window.footer.next.isEnabled()
    window.footer.next.click()
    assert window.step == "tip"
    assert window.footer.sentence.text() == "Put the tip on and calibrate."
    window.footer.back.click()
    assert window.step == "deck"


def test_the_heights_are_saved(app, connected):
    window = connected
    window.platform_height.setValue(70.0)
    window.surface_fields["microscope"].setValue(81.5)
    window.surface_fields["lower_camera"].setValue(59.25)
    window.heights_save.click()
    _until_free(app, window)
    state = window.state
    assert (state.platform_height_mm, state.microscope_surface_mm,
            state.lower_camera_surface_mm) == (70.0, 81.5, 59.25)


def _choose(monkeypatch, chosen, *, platform):
    """The slot dialog answered with `chosen` and the platform switch."""
    from micropick.slices import window as window_module

    def answered(self):
        self.list.clearSelection()
        self._current = chosen
        self.platform.setChecked(platform)
        self._accept()
        return window_module.QDialog.DialogCode.Accepted

    monkeypatch.setattr(window_module._SlotDialog, "exec", answered)


def test_the_address_is_saved_into_settings_json(unconnected, tmp_path):
    window = unconnected
    window.address_field.setText("169.254.10.20")
    window.address_save.click()
    saved = json.loads((tmp_path / "settings.json").read_text("utf-8"))
    assert saved["robot_host"] == "169.254.10.20"
    assert window.rig.address == ("169.254.10.20", 31950)


def test_a_wrong_address_is_refused_and_nothing_saved(unconnected,
                                                     tmp_path):
    window = unconnected
    window.address_field.setText("two words")
    window.address_save.click()
    assert not (tmp_path / "settings.json").exists()
    assert window.rig.address == ("1.1.1.1", 31950)


def test_aligning_the_blade_shows_the_long_cross_and_the_blade(app,
                                                              connected):
    """The switch swaps the short cross for a long one and draws the blade
    found in the microscope's picture, magenta, with where its corner is."""
    import numpy as np

    from micropick.slices.mock import START
    from micropick.slices.window import BLADE_COLOR, CROSS_COLOR

    window = connected
    window.rig.api._pos = np.array(START)    # a new session homes it
    if window.role != "microscope" or window.camera is None:
        pytest.skip("the mock microscope is not shown")
    assert window.view.crosshair
    window.align_switch.setChecked(True)
    assert not window.view.crosshair
    _until(app, lambda: window._found is not None)
    colors = {item.color for item in window.view._overlay}
    assert {CROSS_COLOR, BLADE_COLOR} <= colors
    assert window.align_line.text().startswith("Corner ")
    window.align_switch.setChecked(False)
    assert window.view.crosshair
    assert window.align_line.text() == ""
    assert not {CROSS_COLOR, BLADE_COLOR} & {
        item.color for item in window.view._overlay}


def test_the_corner_said_from_the_middle():
    from micropick.slices.corner import Corner, Line
    from micropick.slices.window import alignment_words

    def at(u, v):
        return Corner(Line(v, 1.5708), Line(u, 0.0), (u, v), (0.3, 0.3))

    assert alignment_words((1600, 1200), None) == "No blade found."
    assert alignment_words((1600, 1200), at(801, 599)).startswith(
        "Corner on the middle")
    assert alignment_words((1600, 1200), at(812, 570)).startswith(
        "Corner 12 px right, 30 px up of the middle")


def test_aligning_turns_itself_off_after_five_minutes(app, connected):
    from micropick.slices.window import ALIGN_LIMIT_MS, ALIGN_OFF_WORDS

    window = connected
    if window.role != "microscope" or window.camera is None:
        pytest.skip("the mock microscope is not shown")
    window.align_switch.setChecked(True)
    assert window._align_limit.isActive()
    assert window._align_limit.interval() == ALIGN_LIMIT_MS
    window._align_limit.timeout.emit()         # five minutes later
    assert not window.align_switch.isChecked()
    assert window.view.crosshair
    assert window._align_notice.text() == ALIGN_OFF_WORDS
    window._align_notice.close()
    window.align_switch.setChecked(True)       # on again: five more minutes
    assert window._align_limit.isActive()
    window.align_switch.setChecked(False)
    assert not window._align_limit.isActive()


def test_a_stop_for_the_hand_is_said_in_a_box(app, connected):
    import numpy as np

    from micropick.slices.mock import START

    window = connected
    if window.role != "microscope" or window.camera is None:
        pytest.skip("the mock microscope is not shown")
    window.rig.api._pos = np.array((START[0] + 2.0, START[1], START[2]))
    window._refresh()
    window.focus_button.click()
    _until_free(app, window)
    assert window._hand_notice is not None
    assert "middle of the picture" in window._hand_notice.text()
    window._hand_notice.close()


def test_the_tool_card_measures_the_needle_and_keeps_the_holder(
        app, connected, monkeypatch):
    """The card's buttons and lines; the measurements themselves, through
    the mock microscope, are `tests/slices/test_tool.py`'s."""
    from datetime import datetime, timezone

    from micropick.workflows.jog import Reached

    window = connected
    if window.role != "microscope" or window.camera is None:
        pytest.skip("the mock microscope is not shown")
    assert window.axis_line.text() == "Axis: not measured."
    assert window.needle_line.text() == "Needle: not measured."
    assert not window.axis_button.isEnabled()      # no map yet
    assert not window.needle_button.isEnabled()

    window.rig.register_manual_tip(51.83)          # the tool on, told
    state = window.state
    # A map of this microscope, as Calibrate stores it (the bench's).
    state.matrix = [[0.00377, -0.000103, 291.697487],
                    [-0.000109, -0.003837, 139.191106]]
    state.map_device, state.map_resolution = window.device, window._size()
    state.map_measured_at = datetime.now(timezone.utc)
    state.blade_across_px, state.blade_up_px = (-1.0, -0.01), (-0.05, -1.0)
    window._refresh()
    assert not window.axis_button.isEnabled()      # the tool is on
    assert window.needle_button.isEnabled()

    def measured(camera, device, *, cancel):
        state.needle_in_l_mm = (-0.89, 0.72)
        state.needle_map_at = state.map_measured_at
        return Reached(window.rig.pose(), "Needle measured and saved.")

    monkeypatch.setattr(window.rig, "measure_needle", measured)
    window.needle_button.click()
    _until_free(app, window)
    window._refresh()
    assert window.needle_line.text() == (
        "Needle -0.890, 0.720 mm from the corner, along and across the "
        "blade.")
    assert "Blade at" in window.points_line.text()

    along, across, radius = window.holder_fields
    radius.setValue(0.0)
    window.holder_save.click()                     # no radius: refused
    assert window.state.holder_in_l_mm is None
    along.setValue(2.0)
    across.setValue(1.5)
    radius.setValue(2.6)
    window.holder_save.click()
    assert window.state.holder_in_l_mm == pytest.approx((2.0, 1.5))
    assert window.state.holder_radius_mm == pytest.approx(2.6)


def test_a_surface_is_touched_stage_by_stage(app, connected, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from micropick.slices import surface

    asked = []

    def question(_parent, title, _text, *args, **kwargs):
        asked.append(title)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    window = connected
    window.rig.register_manual_tip(51.83)
    window.rig.place_device("microscope", 8)
    window._show_step("heights")
    assert window.footer.next.isEnabled()              # optional
    assert window.surface_buttons["microscope"].isChecked()
    assert not window.surface_buttons["lower_camera"].isEnabled()
    assert window.surface_line.text() == "Slot 8 · Z 64.20 · typed"
    assert not window.touch_button.isEnabled()
    window.surface_move.click()
    _until_free(app, window)
    window._refresh()
    assert window._stage == 0
    assert window.stage_line.text().startswith("1. Coarse: 1 mm steps.")
    for _ in range(len(surface.STAGES) - 1):
        window.surface_down.click()
        _until_free(app, window)
        window.touch_button.click()                    # up, and finer
        _until_free(app, window)
        window._refresh()
    assert window.touch_button.text() == "Save surface"
    window.surface_down.click()
    _until_free(app, window)
    window._refresh()
    window.touch_button.click()
    _until_free(app, window)
    window._refresh()
    # The mock has no surface: 9.9 mm from the one typed, asked first.
    assert asked == ["Save this surface?"]
    assert window.state.microscope_surface_at is not None
    assert window.surface_line.text().endswith("measured today")
    assert window.surface_fields["microscope"].value() == pytest.approx(
        window.state.microscope_surface_mm)
    assert window.step_bar.chips[3].done


def test_the_holder_gives_the_well_offset(app, connected):
    window = connected
    assert window.holder_line.text() == "Holder: not measured."
    assert not window.use_holder.isEnabled()
    state = window.state
    # A map, an axis and a holder, as measured.
    state.matrix = [[0.004, 0.0, 290.0], [0.0, -0.004, 140.0]]
    state.map_device, state.map_resolution = "mock", (1600, 1200)
    state.blade_across_px, state.blade_up_px = (1.0, 0.0), (0.0, -1.0)
    state.axis_pixel, state.axis_pose = (800.0, 600.0), (294.4, 136.8, 93.0)
    state.axis_device, state.axis_resolution = "mock", (1600, 1200)
    state.holder_in_l_mm, state.holder_radius_mm = (0.5, 0.5), 2.6
    window._refresh()
    assert window.use_holder.isEnabled()
    window.use_holder.click()
    x, y = (field.value() for field in window.offsets[:2])
    assert state.well_offset[:2] == pytest.approx((x, y))
    assert window.holder_line.text() == (
        f"Holder from the axis: X {-x:+.2f}  Y {-y:+.2f}")


def test_a_plate_is_aligned_then_filled_and_put_back(app, connected,
                                                     monkeypatch):
    import numpy as np
    from PySide6.QtWidgets import QInputDialog

    from micropick.slices import plate

    window = connected
    rig = window.rig
    rig.load("corning_96_wellplate_360ul_flat", 5)
    rig.register_manual_tip(51.83)
    window._refresh()
    slot, _id, definition, _well = window.wells.chosen()
    assert window.align_line.text() == (
        "Not aligned: center the holder over A1 and H12. · next well A1")
    assert not window.well_button.isEnabled()
    for which, well in enumerate(("A1", "H12")):
        window.corner_go[which].click()
        _until_free(app, window)
        # Centered by hand: the plate a little off its drawing.
        xy = plate.nominal(definition, int(slot), well) + (0.6, -0.4)
        rig.api._pos = np.array((*xy, 75.0))
        window.corner_mark[which].click()
        _until_free(app, window)
        window._refresh()
    assert window.align_line.text().startswith("Aligned today · turned +0.00°")
    assert window.well_button.isEnabled()

    window.well_button.click()                      # A1, the next well
    _until_free(app, window)
    rig.aspirate(window.volume.value(), 100.0)
    window._dispense()
    _until_free(app, window)
    window._refresh()
    assert window.wells.chosen()[3] == "B1"
    assert window.align_line.text().endswith("· next well B1")

    monkeypatch.setattr(QInputDialog, "getItem",
                        lambda *args: ("B1", True))
    window.replaced_button.click()                  # out to look, back in
    window._refresh()
    assert window.align_line.text() == (
        "Not aligned: center the holder over A1 and H12. · next well B1")
    assert not window.well_button.isEnabled()

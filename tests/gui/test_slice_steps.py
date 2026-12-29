"""Slice picking's window is a row of steps, Connect › Deck › Tip › Work: it
opens on the first not done, a step whose need is not met is dimmed under
its banner, and Next waits for the step to be done."""

import json
import math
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
    assert [chip.done for chip in chips] == [True, False, False, False]
    assert window.page_banners["deck"].isHidden()
    assert window.page_bodies["deck"].isEnabled()
    assert not window.footer.next.isEnabled()
    assert window.footer.sentence.text() == "Put the microscope on the deck."


def _match_everywhere(app, window, timeout):
    """Match the microscope: its dialog, Search everywhere, Accept."""
    window.match_button.click()
    dialog = window._match_dialog
    assert dialog is not None
    dialog.everywhere_button.click()
    _until(app, lambda: window._matching is None, timeout=timeout)
    assert dialog.found is not None, dialog.status_line.text()
    dialog.accept_button.click()
    _until(app, lambda: window._match_dialog is None)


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
    assert window.surface_line.text() == "Slot 8 · Z 91.00 · typed"
    assert not window.touch_button.isEnabled()
    window.surface_move.click()
    _until_free(app, window)
    window._refresh()
    assert window._stage == 0
    assert window.stage_line.text().startswith("1. Coarse. Lower until")
    # Each stage sets the pad's step; the card's Down goes by the pad's.
    assert window.pad.step == pytest.approx(surface.STAGES[0][1])
    window.pad.set_step(2.0, emit=True)
    z = window.rig.pose()[2]
    window.surface_down.click()
    _until_free(app, window)
    assert window.rig.pose()[2] == pytest.approx(z - 2.0, abs=0.01)
    window.surface_up.click()
    _until_free(app, window)
    window._refresh()
    words = []
    for _ in range(len(surface.STAGES) - 1):
        words.append(window.touch_button.text())
        window.surface_down.click()
        _until_free(app, window)
        window.touch_button.click()                    # up, and finer
        _until_free(app, window)
        window._refresh()
    assert words == ["It is close", "It touches"]
    assert window.touch_button.text() == "Save surface"
    assert window.pad.step == pytest.approx(surface.STAGES[-1][1])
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
    window.rig.register_manual_tip(51.83)          # Plate wants the tool on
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


def _show_frame(monkeypatch, window, frame):
    """The microscope gives `frame` from now on."""
    monkeypatch.setattr(window.camera, "read", lambda: (True, frame.copy()))


def test_a_grid_is_found_drawn_and_its_corner_offered(app, connected,
                                                      monkeypatch):
    import sys
    from pathlib import Path

    from micropick.slices.window import grid_words
    from micropick.viz import overlays

    sys.path.insert(0, str(Path(__file__).parents[1] / "slices"))
    from test_grid import chopped

    window = connected
    window.rig.register_manual_tip(51.83)          # Slice wants the tool on
    assert window._microscope_shown()
    # The tool alone in the picture: no grid.
    window._find_grid()
    _until(app, lambda: window._gridding is None, timeout=30.0)
    assert window.grid_line.text() == "No grid found."
    assert not window.use_corner_button.isEnabled()

    # A slice cut 86 degrees across, the corner set at 90: said, offered.
    frame, _ = chopped(rows_deg=1.0, corner_deg=86.0, seed=5)
    _show_frame(monkeypatch, window, frame)
    window._find_grid()
    assert not window.find_grid_button.isEnabled()
    _until(app, lambda: window._gridding is None, timeout=30.0)
    assert "86" in window.grid_line.text()
    assert window.use_corner_button.isEnabled()

    window.use_corner_button.click()
    assert window.state.grid_corner_deg == pytest.approx(86.0, abs=0.5)
    _until(app, lambda: window._gridding is None, timeout=30.0)
    assert window.grid_line.text() == grid_words(window._grid)
    assert "cuboids" in window.grid_line.text()
    assert not window.use_corner_button.isEnabled()
    cells = [item for item in window.view._overlay
             if isinstance(item, overlays.Polyline) and item.closed
             and len(item.points) == 4]
    assert len(cells) == len(window._grid.cells) > 20

    window.clear_grid_button.click()
    assert window.grid_line.text() == ""
    assert not [item for item in window.view._overlay
                if isinstance(item, overlays.Polyline) and item.closed
                and len(item.points) == 4]


def test_the_cuboid_size_is_kept(app, connected):
    window = connected
    window.cuboid_size.setCurrentText("0.25")
    window._keep_fields()
    assert window.state.cuboid_mm == 0.25
    window.cuboid_size.setCurrentText("7")       # out of reason: held to 2
    window._keep_fields()
    assert window.state.cuboid_mm == 2.0


def test_the_overview_names_the_cuboids_over_the_whole_slice(
        app, connected, monkeypatch):
    """The first overview, dry; the microscope matched in it; the first
    grid sets the numbering; the middle picked, Move dish: moved by hand
    along the grid before, then the rim and the overlap give the shift and
    the new grid is named on the same numbering."""
    import sys
    from pathlib import Path

    import numpy as np

    from micropick.slices import overview as slice_overview
    from micropick.slices.window import registration_of

    sys.path.insert(0, str(Path(__file__).parents[1] / "slices"))
    import test_overview as scenes

    window = connected
    # One quarter turn looked at: the scene's cameras are turned 1.3
    # degrees, and the test does not wait for all four.
    real = slice_overview.register
    monkeypatch.setattr(
        "micropick.slices.window.register",
        lambda *a, **k: real(*a, quarter_turns=(0,), **k))
    _until(app, lambda: window._pose is not None)
    window.rig.register_manual_tip(51.83)          # the tool on, told
    x, y, _ = window._pose
    window.state.overview_pose = (x, y, window.rig.overview_floor() + 1.0)
    window._refresh()
    window.overview_go.click()
    _until(app, lambda: window._worker is None and window._at_overview_pose(),
           timeout=20.0)
    dry = scenes.Scene(seed=4)
    moved = dry.moved(np.array((-2.1, 0.8)))

    # Each camera, opened again, shows what `frames` holds for its role.
    frames = {}
    import micropick.slices.window as window_module
    # The pictures here are drawn unmirrored, as the bench's default.
    monkeypatch.setattr(window_module, "MOCK_MIRRORED", False)
    opened = window_module.open_mock_camera

    def open_camera(role, name, robot):
        camera = opened(role, name, robot)
        camera.read = lambda: (True, frames[role].copy())
        return camera

    monkeypatch.setattr(window_module, "open_mock_camera", open_camera)
    monkeypatch.setattr(window_module, "SETTLE_MS", 0)

    def show(role, scene=None, micro=None):
        if scene is not None:
            upper, frames["microscope"] = scenes._pictures(scene)
            frames["upper"] = upper
        if micro is not None:
            frames["microscope"] = micro
        if window.camera is not None and window.role == role:
            window.camera.read = lambda: (True, frames[role].copy())
        window._show_role(role)
        _until(app, lambda: window._opening is None and window.role == role,
               timeout=20.0)
        window._refresh()

    show("upper", dry)
    assert window.take_overview.isEnabled()
    window.take_overview.click()
    _until(app, lambda: window._overviewing is None, timeout=20.0)
    held = window.state.slice_overview
    assert held is not None and Path(held.image).exists()
    assert "First overview" in window.slice_line.text()
    assert not window.take_overview.isEnabled()    # the first only

    show("microscope", dry)
    _match_everywhere(app, window, timeout=60.0)
    assert window.state.overview_match is not None
    assert "matched" in window.match_line.text()
    assert window.overview_switch.isChecked()      # shown once matched
    window.overview_switch.setChecked(False)

    # Again: the match before is the box at the start, searched in; Draw
    # again clears it; Use my box takes the box; Cancel keeps the match.
    kept = window.state.overview_match
    window.match_button.click()
    dialog = window._match_dialog
    box = dialog.picture.box
    assert box is not None and dialog.picture.earlier is not None
    dialog.box_button.click()
    _until(app, lambda: window._matching is None, timeout=60.0)
    assert dialog.found is not None, dialog.status_line.text()
    assert dialog.accept_button.isEnabled()
    dialog.again_button.click()
    assert dialog.picture.box is None and dialog.found is None
    assert not dialog.accept_button.isEnabled()
    assert not dialog.box_button.isEnabled()
    dialog.picture.set_box(box)
    dialog.use_box_button.click()
    assert dialog.found is not None and dialog.found.score == 0.0
    dialog.cancel_button.click()
    _until(app, lambda: window._match_dialog is None)
    assert window.state.overview_match == kept

    window._show_step("slice")
    # Slice's page opens on the upper camera; the grid is the microscope's
    _until(app, lambda: window._opening is None and window.role == "upper",
           timeout=20.0)
    show("microscope")
    window._find_grid()
    _until(app, lambda: window._gridding is None, timeout=30.0)
    assert window.state.slice_overview.lattice is not None
    # The slice's own names: R0C0 where the dish's middle is, not the
    # first cell seen.
    from micropick.slices.picking import row_col
    start = row_col(window._names["R1C1"])
    assert start != (1, 1)
    lattice = slice_overview.Lattice(*window.state.slice_overview.lattice)
    i, j = lattice.index(window.state.slice_overview.dish_center)
    assert 0.0 <= i < 1.0 and 0.0 <= j < 1.0
    first = dict(window._names)
    # The slice numbered: water, then Picking, which waits for the plate.
    _until(app, lambda: window.step == "picking")
    assert not window.step_bar.isVisible() or window.step_bar.isHidden()
    assert not window.page_bodies["picking"].isEnabled()

    # A plate put down and aligned: Picking, open.
    from datetime import datetime, timezone

    from micropick.slices.store import Placement
    load = "corning_96_wellplate_360ul_flat"
    window.rig.set_slot(5, load, False)
    window._refresh()
    window.state.placements["5"] = Placement(
        load_name=load, turn_deg=0.0, shift=(0.0, 0.0), rim_z=80.0,
        spacing_error_mm=0.0, measured_at=datetime.now(timezone.utc),
        next_well="A1")
    window._refresh()
    _until(app, lambda: window.step == "picking")
    assert window.page_bodies["picking"].isEnabled()

    # The middle picked, then Move dish: the grid before drawn alone.
    x0, y0, _, _ = slice_overview.pick_area(scenes.MICRO)
    _, micro = scenes._pictures(dry)
    show("microscope", micro=scenes._picked(micro, (x0, y0)))
    _until(app, lambda: not window.rig.lease.busy)
    window._refresh()
    # A whole slice in view: nothing free on the blades' far sides yet.
    assert "Choose the next in Continue" in window.target_line.text()
    window.state.blade_across_px = (1.0, 0.0)      # measured another way
    window.state.blade_up_px = (0.0, -1.0)
    window._refresh()
    assert "Check the tool" in window.target_line.text()
    window.state.blade_across_px = (-1.0, 0.0)     # as mounted: left, up
    window._refresh()
    # A whole slice: nothing free on its top and left, so no choice; the
    # operator chooses in Continue, the cuboid and the well.
    assert "Choose the next in Continue" in window.target_line.text()
    asked = {}

    def accept(dialog):
        asked["cells"] = [dialog.cells.itemText(i)
                          for i in range(dialog.cells.count())]
        dialog.cells.setCurrentText(asked["cells"][3])
        dialog.wells.setCurrentText("B2")
        return window_module.QDialog.DialogCode.Accepted

    monkeypatch.setattr(window_module._ContinueDialog, "exec", accept)
    window.continue_button.click()
    assert window._chosen_cell == asked["cells"][3]
    assert window.state.placements["5"].next_well == "B2"
    assert window.state.placements["5"].turn_deg == 0.0   # still aligned
    assert window.target_line.text().startswith(
        f"Next: {asked['cells'][3]} · chosen")
    # Cut: the corner on the chosen cuboid's bottom right through the map,
    # down to just under the membrane, then lifted a little.
    window.state.map_z_mm = None
    window._refresh()
    assert not window.cut_button.isEnabled()

    from micropick.slices.calibration import PixelToRobot
    pixel_map = PixelToRobot(((0.004, 0.0, 200.0), (0.0, 0.004, 150.0)))
    window._microscope_map = lambda: pixel_map
    window.state.map_z_mm = 70.0
    window._refresh()
    assert window.cut_button.isEnabled()
    # The pictures for the pick-up's check, as `read` shows them here.
    window.camera.read_after = (
        lambda t, skip=0, timeout=2.0: frames["microscope"].copy())
    said = []
    window.refuse = said.append
    # The heights not measured: said on the card, asked once before a cut.
    assert not window.heights_banner.isHidden()
    heights_asked = []
    monkeypatch.setattr(window, "_ask_heights",
                        lambda: heights_asked.append(1) or "cut")
    window.cut_button.click()
    _until(app, lambda: window._worker is None, timeout=20.0)
    assert said == []
    assert heights_asked == [1]
    del window.refuse
    assert window._pose[2] == pytest.approx(70.0 - 0.02 + 0.2, abs=0.01)
    u, v = next(cell for cell in window._grid.cells
                if window._names.get(cell.name) == asked["cells"][3]
                ).corners[2]
    assert window._pose[:2] == pytest.approx(tuple(pixel_map.robot(u, v)),
                                             abs=0.01)
    # Drag out: with every other cell counted empty, a short way up and
    # left at the drag's speed.
    assert window.drag_button.isEnabled()
    held = window.state.slice_overview
    before = list(held.skipped)
    held.skipped[:] = [n for n in window._names.values()
                       if n != asked["cells"][3]]
    cut_at = window.rig.cut_at
    window.refuse = said.append
    window.drag_button.click()
    _until(app, lambda: window._worker is None, timeout=20.0)
    assert said == []
    del window.refuse
    assert window._pose[2] == pytest.approx(cut_at[2], abs=0.01)
    assert 0.0 < math.dist(window._pose[:2], cut_at[:2]) <= 1.5
    assert not window.drag_button.isEnabled()        # cut again first
    # Pick up: aspirated at the pick-up's own flow, risen, and the pictures
    # compared; picked, the cuboid is out of the slice.
    from micropick.slices import check
    assert window.rig.before_cut is not None
    looked = {}

    def compare(before, after, regions, name):
        looked.update(regions=regions, name=name)
        return check.Verdict(check.PICKED, f"{name} picked up.")

    monkeypatch.setattr(check, "compare", compare)
    assert window.pick_button.isEnabled()
    window.refuse = said.append
    window.pick_button.click()
    _until(app, lambda: window._worker is None, timeout=20.0)
    assert said == []
    del window.refuse
    assert looked["name"] == asked["cells"][3]
    assert looked["regions"].neighbors == {}         # all counted empty
    assert asked["cells"][3] in held.picked
    assert window.state.in_tip_ul == pytest.approx(5.0)
    assert not window.pick_button.isEnabled()
    # Wash: over the lower camera's middle, then the lower camera shown and
    # the cuboids there counted (the stand-in, in mock).
    from micropick.slices.mock import DEVICES
    state = window.state
    state.lower_device = DEVICES["lower"]
    state.lower_camera_slot = 3
    state.lower_camera_surface_mm = 70.0
    state.wash_wait_s = 0.0
    assert not window.wash_button.isEnabled()        # not calibrated
    state.lower_matrix = [[0.01, 0.0, 180.0], [0.0, 0.01, 100.0]]
    state.lower_map_device = DEVICES["lower"]
    state.lower_map_resolution = (4000, 3000)
    frames["lower"] = np.full((3000, 4000, 3), 30, np.uint8)
    frames["lower"][1500:1540, 2000:2040] = 230      # one cuboid's size

    def open_lower(role, name, robot):
        camera = open_camera(role, name, robot)
        camera.read_after = lambda t, skip=0, timeout=2.0: frames[role].copy()
        return camera

    monkeypatch.setattr(window_module, "open_mock_camera", open_lower)
    window._refresh()
    assert window.wash_button.isEnabled()
    window.refuse = said.append
    window.wash_button.click()
    _until(app, lambda: window._worker is None, timeout=20.0)
    _until(app, lambda: window._wash_count is not None, timeout=20.0)
    assert said == []
    del window.refuse
    assert window.shown == "lower"
    assert window._wash_count.n == 1
    assert window.state.in_tip_ul == 0.0
    assert not window.wash_button.isEnabled()
    assert not window.view.double_click_fits
    # Picked up again from the middle of the cuboid's box (its code kept, a
    # double click no longer bound: only the wheel works on the picture).
    window._double_clicked(2010.0, 1530.0)
    _until(app, lambda: window._worker is None, timeout=20.0)
    assert window.state.in_tip_ul == pytest.approx(5.0)
    xy = window.rig.lower_xy(2020.0, 1520.0)
    assert window.rig.aspirated_at[:2] == pytest.approx(xy, abs=0.01)
    # Into the well: the plate's next one, the deposit written and the
    # well's photo taken with the upper camera, then the microscope again.
    from micropick.slices import records
    slot, _id, definition = window.wells.chosen()[:3]
    well = window.rig.placement(int(slot), definition).next_well
    window.state.upper_offset_mm = (5.0, -5.0)      # the photo goes by it
    assert window.deposit_button.isEnabled()
    window.refuse = said.append
    window.deposit_button.click()
    _until(app, lambda: window._worker is None, timeout=20.0)
    _until(app, lambda: window._photographing is None
           and window._photo_due is None and window.role == "microscope",
           timeout=60.0)   # two cameras opened
    assert said == []
    del window.refuse
    row = records.read()[-1]
    assert (row.cell, row.well) == (asked["cells"][3], well)
    assert (window._frames_folder() / row.photo).exists()
    from micropick.slices import plate as slice_plate
    under = slice_plate.target(
        window.rig.plate_fit(int(slot), definition),
        slice_plate.nominal(definition, int(slot), well))
    assert window._pose[:2] == pytest.approx(
        (under[0] + 5.0, under[1] - 5.0), abs=0.01)   # the camera over it
    assert window.rig.placement(int(slot), definition).next_well != well
    assert window.state.in_tip_ul == 0.0
    assert not window.deposit_button.isEnabled()
    # Auto: the same cuboid once more, every step after the last by itself,
    # to the well's photo; then no cuboid is left and it stops, said.
    assert window._phase == "cut"
    held.picked.remove(asked["cells"][3])
    window._chosen_cell = asked["cells"][3]
    rows = len(records.read())
    window.mode_choice.setCurrentText("Auto")
    assert window.step_button.text() == "Run"
    window.refuse = said.append
    window.step_button.click()
    assert window._auto
    _until(app, lambda: not window._auto and window._worker is None
           and window._photographing is None, timeout=120.0)
    del window.refuse
    assert len(records.read()) == rows + 1
    assert asked["cells"][3] in held.picked
    assert window._phase == "cut"
    assert len(said) == 1 and said[0]                # nothing left: said
    window.mode_choice.setCurrentText("Confirm")
    assert window.step_button.text() == "Cut"        # the step next
    window.mode_choice.setCurrentText("Manual")
    assert window.step_button.isHidden()
    monkeypatch.setattr(window_module, "open_mock_camera", open_camera)
    held.picked.remove(asked["cells"][3])
    held.skipped[:] = before
    # Its settings fold away, kept as typed.
    assert not window.pick_section.body.isVisible()
    field = window.pick_fields["drag_max_mm"]
    field.setValue(2.0)
    field.editingFinished.emit()
    assert window.state.drag_max_mm == 2.0
    del window._microscope_map
    window._chosen_cell = None
    assert window.dish_cal_button.isEnabled()
    window.dish_cal_button.click()
    assert window._moving == "rise"                # the tool out first
    _until(app, lambda: window._moving == "move", timeout=20.0)
    assert window._pose[2] >= window.rig.motion.travel_z - 0.5
    assert window.side.currentWidget() is window.move_page
    assert window.finish_move.isEnabled()
    window.stage_bar.chips[0].click()              # no leaving meanwhile
    assert window.side.currentWidget() is window.move_page

    # Turned while moving: said, and Finish moving gray until turned back.
    _, turned = scenes._pictures(dry.moved(np.array((0.0, 0.0)),
                                           turn_deg=1.0))
    frames["microscope"] = turned
    window._look_while_moving()
    _until(app, lambda: window._move_look is None, timeout=30.0)
    assert "turn the dish back" in window.move_line.text()
    assert not window.finish_move.isEnabled()

    upper, micro = scenes._pictures(moved)
    truth = (slice_overview._rotation(-scenes.MICRO_TURN)
             @ np.array((-2.1, 0.8)) / scenes.MICRO_MM)
    frames["upper"] = upper
    frames["microscope"] = scenes._picked(micro, (x0 + truth[0],
                                                  y0 + truth[1]))
    window._look_while_moving()
    _until(app, lambda: window._move_look is None, timeout=30.0)
    assert "Cuts at" in window.move_line.text()
    assert window.finish_move.isEnabled()

    # Finish moving: the overview position, the rim, the grid, by itself.
    window.finish_move.click()
    _until(app, lambda: window._moving is None, timeout=60.0)
    assert window.step == "picking"                # back where it came from
    assert window.side.currentWidget() is window.pages["picking"]
    assert window.role == "microscope"
    held = window.state.slice_overview
    assert held.moves == 1 and held.rim_center is not None
    # The shift is the overlap's: to the micrometer, not the rim's.
    shift = slice_overview.micro_shift(
        registration_of(window.state.overview_match), held.shift)
    assert shift == pytest.approx(tuple(truth), abs=1.5)
    assert "unsure" not in window.grid_line.text()
    # The dish went 2.1 mm left: the field now shows cuboids 5 columns to
    # the right of the first.
    _, col = row_col(window._names["R1C1"])
    assert col - start[1] in (5, 6)
    assert first != window._names

    # Manual's tab and back by another tab, the picture as it was: picking
    # goes on.
    window.stage_bar.chips[4].click()
    assert window.step == "manual"
    window.stage_bar.chips[0].click()              # elsewhere: no look yet
    assert window.step != "manual" and window._manual_pending
    window.stage_bar.chips[3].click()              # Picking: looked at
    _until(app, lambda: window._manual_check is None
           and not window._manual_check_due, timeout=20.0)
    assert window.step == "picking"
    assert not window._must_calibrate
    assert window.continue_button.isEnabled()
    # Manual and back, the dish touched meanwhile: Dish calibration first.
    window._enter_manual()
    frames["microscope"] = np.roll(frames["microscope"], 40, axis=1)
    window.manual_back.click()
    _until(app, lambda: window._manual_check is None
           and not window._manual_check_due, timeout=20.0)
    assert window._must_calibrate
    assert not window.continue_button.isEnabled()
    assert "Dish calibration first" in window.picking_line.text()
    assert window.dish_cal_button.isEnabled()

    window.overview_switch.setChecked(True)
    kinds = {type(item).__name__ for item in window.view._overlay}
    assert "Polyline" in kinds          # the field and the cells, no rim


def test_the_mock_slice_is_overviewed_matched_and_numbered(app, connected):
    """On the mock's own cameras, nothing drawn here: the dish found from
    above, the microscope matched in it (mirrored, as the mock is), the
    grid found and numbered, and Slice done."""
    from micropick.slices import mock

    window = connected
    refused = []
    window.refuse = refused.append
    rig = window.rig
    rig.register_manual_tip(51.83)
    rig.place_device("microscope", 8)
    z = max(rig.overview_floor() + 1.0, 140.0)
    rig.api.move_to_coordinates((*mock.DISH_CENTER, z), min_z_height=1,
                                force_direct=True, verbose=False)
    rig.save_overview_pose()
    window._read_pose()
    _until(app, lambda: window._reading is None)
    window._show_step("slice", force=True)

    def show(role):
        window._show_role(role)
        _until(app, lambda: window._opening is None and window.role == role
               and window.camera is not None, timeout=20.0)
        window._refresh()

    show("upper")
    window.take_overview.click()
    _until(app, lambda: window._overviewing is None, timeout=30.0)
    assert window.state.slice_overview is not None
    show("microscope")
    _match_everywhere(app, window, timeout=180.0)
    match = window.state.overview_match
    assert match is not None and match.mirrored
    assert match.scale == pytest.approx(
        mock.TRUE_MAP.mm_per_px / 0.02633, rel=0.03)
    window.find_grid_button.click()
    _until(app, lambda: window._gridding is None, timeout=30.0)
    window._refresh()
    assert window.state.slice_overview.lattice is not None, (
        window.grid_line.text(), refused)
    assert window.stage_bar.chips[2].done


def test_the_overview_position_keeps_the_tool_over_the_dish(app, connected):
    """The tool stays on: the robot is told so, and its end is kept above
    the dish's top at the overview position."""
    from micropick.slices import surface

    window = connected
    rig = window.rig
    _until(app, lambda: window._pose is not None)
    assert "Manual tip on" in rig.overview_refusal(200.0)
    rig.register_manual_tip(51.83)
    floor = rig.overview_floor()
    assert floor == pytest.approx(window.state.microscope_surface_mm
                                  + window.state.dish_height_mm + 5.0)
    assert rig.overview_refusal(floor + 0.1) == ""
    assert "Too low over the dish" in rig.overview_refusal(floor - 1.0)
    # beside the dish, where the upper camera over it leaves the tool, the
    # tool may stand lower
    assert rig.overview_refusal(floor - 1.0, (0.0, 0.0)) != ""
    window.state.microscope_slot = 8
    cx, cy = rig.dish_center()
    reach = window.state.dish_diameter_mm / 2 + 5.0
    assert "Too low" in rig.overview_refusal(floor - 1.0, (cx, cy))
    assert rig.overview_refusal(floor - 20.0, (cx + reach + 1.0, cy)) == ""
    # never under the microscope's floor, a jog step's
    under = surface.floor(window.state, "microscope") - 0.5
    assert "Not reachable" in rig.overview_refusal(under,
                                                   (cx + reach + 1.0, cy))
    window.state.overview_pose = (cx, cy, floor - 1.0)
    from micropick.slices.rig import SliceRefused
    with pytest.raises(SliceRefused, match="Too low"):
        rig.to_overview_pose()
    # not saved: the calibration's X Y at the top, the camera then brought
    # over the dish by hand
    window.state.overview_pose = None
    reached = rig.to_overview_pose()
    assert reached.pose[:2] == pytest.approx((cx, cy), abs=0.01)
    assert reached.pose[2] == pytest.approx(rig.motion.travel_z, abs=0.01)
    assert reached.said.startswith("At the calibration's X Y, at the top.")


def test_a_slice_is_named_with_the_slices_before_and_after(app, connected,
                                                           monkeypatch):
    from micropick.slices import window as window_module
    from datetime import datetime

    from micropick.slices.window import next_name

    assert next_name("S12") == "S13"
    assert next_name("rat3_s009") == "rat3_s010"
    assert next_name("left") == "left-2"
    day = datetime(2026, 12, 29)
    assert next_name("20261228_T1_S1", day) == "20261229_T1_S2"
    assert next_name("", day) == "20261229_T1_S1"
    window = connected
    window.slice_fields["slice_name"].setText("S7")
    window.slice_fields["slice_before"].setText("S6")
    window._keep_slice_names()
    assert (window.state.slice_name, window.state.slice_before) == ("S7", "S6")
    monkeypatch.setattr(window_module.QMessageBox, "question",
                        lambda *a, **k: window_module.QMessageBox
                        .StandardButton.Yes)
    window._new_slice()
    # The next in the stack: this one before it.
    assert window.state.slice_name == "S8"
    assert window.state.slice_before == "S7"
    assert window.state.slice_after == ""
    assert window.slice_fields["slice_name"].text() == "S8"


def test_the_surface_line_names_the_calibration_taken(connected):
    window = connected
    window.rig.set_slot(8, "microscope", False)
    window.state.map_z_mm = 99.5
    window._surface_device = "microscope"
    line, _stage = window._surface_words()
    assert line == "Slot 8 · Z 91.00 · typed · calibrated at Z 99.50"


def test_picking_asks_once_with_the_heights_not_measured(connected,
                                                        monkeypatch):
    window = connected
    window.rig.set_slot(8, "microscope", False)
    answers = ["", "measure", "cut"]
    asked = []

    def ask():
        asked.append(1)
        return answers[len(asked) - 1]

    monkeypatch.setattr(window, "_ask_heights", ask)
    window._show_step("picking", force=True)
    assert not window._heights_checked()           # canceled
    assert window.step == "picking"
    assert not window._heights_checked()           # to Heights
    assert window.step == "heights"
    assert window._heights_checked()               # cut anyway
    assert window._heights_checked()               # not asked again
    assert len(asked) == 3


def test_measured_heights_are_not_asked_about(connected, monkeypatch):
    window = connected
    window.rig.set_slot(8, "microscope", False)
    from datetime import datetime, timezone
    window.state.microscope_surface_at = datetime.now(timezone.utc)
    monkeypatch.setattr(window, "_ask_heights", lambda: pytest.fail("asked"))
    assert window._heights_checked()
    window._show_step("picking", force=True)
    window._refresh()
    assert window.heights_banner.isHidden()


def test_manual_is_a_tab_beside_picking_from_any_page(connected):
    window = connected
    window._show_step("deck")
    assert not window.stop_button.isHidden()
    assert len(window.stage_bar.chips) == 5
    window.stage_bar.chips[4].click()
    assert window.step == "manual"
    assert window.manual_back.text() == "Back to Deck"
    assert not window.manual_line.isVisibleTo(window)   # Picking's check only
    assert window.page_bodies["manual"].isEnabled()      # robot only
    window.manual_back.click()
    assert window.step == "deck"
    window.stage_bar.chips[4].click()
    window.stage_bar.chips[1].click()              # any tab leaves it
    assert window.step == "plate"


def test_the_manual_tab_shows_a_triangle(connected):
    chips = connected.stage_bar.chips
    assert chips[-1].triangle and not any(c.triangle for c in chips[:-1])


def test_the_lower_camera_turned_on_the_cameras_card(connected):
    """A rotation chosen opens the shown camera again with its frames
    turned, and is kept; the microscope has none to choose."""
    window, app = connected, QApplication.instance()
    assert "microscope" not in window.rotations
    window._show_role("lower")
    _until(app, lambda: window.camera is not None and window.role == "lower")
    w, h = window.camera.resolution
    turn = window.rotations["lower"]
    turn.setCurrentIndex(turn.findData(270))
    window._rotation_chosen("lower")
    _until(app, lambda: window._opening is None and window.camera is not None
           and getattr(window.camera, "degrees", 0) == 270)
    assert window.camera.resolution == (h, w)
    _until(app, lambda: window.camera.read()[0])
    assert window.camera.read()[1].shape[:2] == (w, h)
    assert window.state.rotations == {"lower": 270}


def test_a_robot_that_does_not_finish_frees_the_window(connected,
                                                       monkeypatch, caplog):
    """A request given up on ends the job: the robot free again, said in
    words, the failure in the log."""
    import logging

    import requests

    from micropick.slices.window import ROBOT_SLOW
    window, app = connected, QApplication.instance()
    said = []
    monkeypatch.setattr(window, "refuse", said.append)

    def stuck():
        raise requests.ReadTimeout("read timed out")

    with caplog.at_level(logging.INFO, logger="micropick.slices.window"):
        assert window._run(stuck, "dropping the tip")
        _until(app, lambda: window._worker is None)
    assert said == [ROBOT_SLOW]
    assert not window.rig.lease.busy
    assert "failed: dropping the tip" in caplog.text
    assert "start: dropping the tip" in caplog.text


def test_stop_stops_the_robot_at_once(connected, monkeypatch):
    """STOP (and Esc) tells the robot to stop its session at once, without
    waiting for the job in hand, and says Home goes on."""
    from micropick.slices.window import STOPPED
    window, app = connected, QApplication.instance()
    said = []
    monkeypatch.setattr(window, "refuse", said.append)
    assert window._run(lambda: time.sleep(0.5), "moving the tool")
    assert window.stop_button.isEnabled()
    window._stop()
    window._stop()                                 # once is enough
    _until(app, lambda: window._worker is None
           and window._stopping is None)
    assert said[0] == "Stopping…"
    assert said[-1] == STOPPED
    assert said.count(STOPPED) == 1
    assert ("create_run",) in window.rig.api.calls  # the mock's stop
    assert not window.rig.lease.busy


def test_a_steps_page_opens_on_its_camera(app, connected):
    """Tip on the microscope, Slice on the upper camera, Heights on the
    camera of the surface chosen (the operator, 2026-12-28)."""
    window = connected

    def shown(role):
        _until(app, lambda: window._opening is None and window.role == role,
               timeout=20.0)
        return window.shown == role

    window._show_step("slice")
    assert shown("upper")
    window._show_step("tip")
    assert shown("microscope")
    window.state.lower_camera_slot = 2
    window._show_step("heights")
    window._choose_surface("lower_camera")
    assert shown("lower")
    window._choose_surface("microscope")
    assert shown("microscope")


def test_the_overview_without_a_rim_is_retaken_and_laid_over_the_live(
        app, connected, monkeypatch):
    """No rim in the picture: the overview is taken all the same, the
    picture's middle for the dish's; Retake replaces it, the names kept;
    Show overview lays it over the live upper picture at the opacity
    chosen (the bench, 2026-12-28)."""
    from micropick.slices import mock
    from micropick.slices import window as window_module

    window = connected
    rig = window.rig
    rig.register_manual_tip(51.83)
    rig.place_device("microscope", 8)
    z = max(rig.overview_floor() + 1.0, 140.0)
    rig.api.move_to_coordinates((*mock.DISH_CENTER, z), min_z_height=1,
                                force_direct=True, verbose=False)
    rig.save_overview_pose()
    window._read_pose()
    _until(app, lambda: window._reading is None)
    window._show_step("slice", force=True)
    _until(app, lambda: window._opening is None and window.role == "upper"
           and window.camera is not None, timeout=20.0)

    def no_rim(*_a, **_k):
        raise window_module.NotFound("No dish found.")

    monkeypatch.setattr(window_module, "find_dish", no_rim)
    window._refresh()
    window.take_overview.click()
    _until(app, lambda: window._overviewing is None, timeout=30.0)
    held = window.state.slice_overview
    assert held is not None and not held.rim_seen
    w, h = window.camera.resolution
    assert held.dish_center == (w / 2.0, h / 2.0)
    first = held.image
    held.lattice = ((1.0, 2.0), (3.0, 0.0), (0.0, 3.0))   # numbered before

    window._refresh()
    assert window.retake_overview.isEnabled()
    time.sleep(1.1)                         # a new file name, by the second
    window.retake_overview.click()
    _until(app, lambda: window._overviewing is None, timeout=30.0)
    held = window.state.slice_overview
    assert held.image != first and held.lattice is not None

    window.overview_switch.setChecked(True)
    blended = window.view._camera
    assert isinstance(blended, window_module.Blended)
    assert window.overview_opacity.isEnabled()
    window.overview_opacity.setValue(30)
    assert blended.opacity == pytest.approx(0.3)
    ok, frame = blended.read()
    assert ok and frame.shape == (h, w, 3)
    window.overview_switch.setChecked(False)
    assert window.view._camera is window.camera

    # The Dish page's own: the upper camera at the overview position, the
    # overview over it at the same opacity; off, the microscope again.
    monkeypatch.setattr(window_module, "grid_marks", lambda *a, **k: [])
    window._before = (None, None)        # the grid before, not looked at
    window._moving = "move"
    window._show_role("microscope")
    _until(app, lambda: window._opening is None
           and window.role == "microscope", timeout=20.0)
    window._refresh()
    assert window.dish_overview_switch.isEnabled()
    window.dish_overview_switch.setChecked(True)
    _until(app, lambda: isinstance(window.view._camera,
                                   window_module.Blended), timeout=20.0)
    assert window.view._camera.opacity == pytest.approx(0.3)
    assert window.dish_opacity.value() == 30
    window.dish_overview_switch.setChecked(False)
    _until(app, lambda: window._opening is None
           and window.role == "microscope", timeout=20.0)
    assert not isinstance(window.view._camera, window_module.Blended)
    window._moving = window._before = None


def test_the_tip_page_says_a_job_is_running(app, connected):
    """Some of the Tip page's jobs take a while: its footer's left says one
    runs, and for how long, until it ends."""
    import threading

    window = connected
    window._show_step("tip")
    _until_free(app, window)
    go = threading.Event()
    assert window._run(lambda: go.wait(10), "finding focus")
    window._refresh()
    assert window.footer.tag.isVisibleTo(window)
    assert window.footer.tag.text() == "RUNNING"
    assert window.footer.sentence.text().startswith("Finding focus… ")
    go.set()
    _until_free(app, window)
    window._refresh()
    assert not window.footer.tag.isVisibleTo(window)
    assert not window._busy_timer.isActive()


def test_camera_go_to_well_waits_for_the_alignment_and_the_offset(app,
                                                                  connected):
    """Camera go to well puts the upper camera over the chosen well as the
    plate lies: gray until the plate is aligned and the camera's offset
    saved."""
    window = connected
    window._show_step("plate")
    _until_free(app, window)
    window._refresh()
    assert window.camera_well_button.text() == "Camera go to well"
    assert not window.camera_well_button.isEnabled()
    assert (window.camera_well_button.minimumWidth()
            >= window.camera_well_button.sizeHint().width())
    assert (window.replaced_button.minimumWidth()
            >= window.replaced_button.sizeHint().width())


def test_enter_or_a_click_elsewhere_gives_the_keys_back(app, connected,
                                                         monkeypatch):
    """A field keeps the keyboard while typed in; Enter in it or a press
    anywhere else in the window takes it off, so the robot's keys work."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QMouseEvent
    from PySide6.QtWidgets import QApplication

    window = connected
    field = window.address_field
    left = []
    monkeypatch.setattr(field, "clearFocus", lambda: left.append(True))
    monkeypatch.setattr(QApplication, "focusWidget", lambda: field)
    assert window._typing()
    press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(1, 1),
                        QPointF(1, 1), Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)
    window.eventFilter(field, press)            # in the field: kept
    assert left == []
    window.eventFilter(window.robot_line, press)
    assert left == [True]
    enter = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return,
                      Qt.KeyboardModifier.NoModifier)
    window.eventFilter(field, enter)
    _until(app, lambda: len(left) == 2)


def test_the_grid_card_says_to_switch_to_the_microscope(app, connected):
    """Find grid looks at the microscope's picture: while another camera
    is shown the card says so, and nothing once the microscope is."""
    window = connected
    window._show_step("slice")
    window._show_role("upper")
    _until(app, lambda: window.role == "upper" and window.camera is not None)
    window._refresh()
    assert window.grid_hint.text() == ("Switch to the microscope to find "
                                       "the grid.")
    assert not window.find_grid_button.isEnabled()
    window._show_role("microscope")
    _until(app, lambda: window._microscope_shown())
    window._refresh()
    assert window.grid_hint.text() == ""


def test_the_plate_page_retracts_and_stays_shown_once_done(app, connected):
    """Retract takes the tool straight up to the travel height; the plate
    done, its page stays shown (a well is tried there after the corners)."""
    from types import SimpleNamespace

    window = connected
    window.rig.register_manual_tip(51.83)
    window._show_step("plate")
    _until_free(app, window)
    window.rig.motion.tip_to(window.rig.pose()[:2], 60.0)
    window._refresh()
    assert window.plate_retract.isEnabled()
    window.plate_retract.click()
    _until_free(app, window)
    assert window.rig.pose()[2] == pytest.approx(window.rig.motion.travel_z,
                                                 abs=0.01)
    window._was_done["plate"] = False
    states = {step: SimpleNamespace(done=step == "plate")
              for step in ("plate", "slice")}
    window._go_on(states)
    app.processEvents()
    assert window.step == "plate"


def test_the_connect_page_says_home_and_connect_is_running(app, connected,
                                                           monkeypatch):
    """Home and connect takes a while: the Connect page's footer says it
    runs, and for how long."""
    import threading

    window = connected
    window._show_step("connect")
    _until_free(app, window)
    go = threading.Event()
    monkeypatch.setattr(window.rig, "new_session", lambda: go.wait(10))
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)
    window.home_button.click()
    window._refresh()
    assert window.footer.tag.text() == "RUNNING"
    assert window.footer.sentence.text().startswith("Homing… ")
    go.set()
    _until_free(app, window)
    window._refresh()
    assert not window.footer.tag.isVisibleTo(window)


def test_show_grid_angle_puts_the_cuts_against_the_blade(app, connected,
                                                         monkeypatch):
    """The cuts found on the live microscope, against the blade's two
    directions at the calibration: to turn the dish by hand until they
    agree, before the first overview."""
    import sys
    from pathlib import Path

    from micropick.slices.window import blade_turns, grid_angle_words

    sys.path.insert(0, str(Path(__file__).parents[1] / "slices"))
    from test_grid import chopped

    window = connected
    assert window._microscope_shown()
    assert grid_angle_words(None, None, None) == (
        "The blade's angle is not measured: Calibrate first.")
    # The blades along x and y of the picture; the cuts 1 degree turned.
    window.state.blade_across_px = (-1.0, 0.0)
    window.state.blade_up_px = (0.0, -1.0)
    frame, _ = chopped(rows_deg=1.0, corner_deg=90.0, seed=5)
    _show_frame(monkeypatch, window, frame)
    window.grid_angle_switch.setChecked(True)
    assert window.dish_grid_angle_switch.isChecked()      # its twin
    _until(app, lambda: (window._look_for_grid_angle()
                         or window.grid_angle_line.text().startswith("Rows")),
           timeout=30.0)
    rows, cols = blade_turns(window._angle_grid, (-1.0, 0.0), (0.0, -1.0))
    assert rows == pytest.approx(1.0, abs=0.3)
    assert cols == pytest.approx(1.0, abs=0.3)
    assert window.dish_grid_angle_line.text() == window.grid_angle_line.text()
    window.dish_grid_angle_switch.setChecked(False)
    assert not window.grid_angle_switch.isChecked()
    assert window.grid_angle_line.text() == ""

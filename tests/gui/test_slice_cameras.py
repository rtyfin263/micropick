"""Slice picking's window shows one of three cameras at a time, switched by
the buttons over the picture; a click moves the tool only on the
microscope's picture."""

import os
import time

import pytest

pytest.importorskip("PySide6", reason="the gui extra is not installed")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                     # noqa: E402

from micropick.slices import cameras                           # noqa: E402
from micropick.slices.mock import DEVICES, mock_robot          # noqa: E402
from micropick.slices.rig import RESOLUTION, Rig               # noqa: E402
from micropick.slices.store import SliceState, load_state      # noqa: E402
from micropick.slices.window import SliceWindow                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    rig = Rig(SliceState(), api=mock_robot(), mock=True)
    shown = SliceWindow(rig)
    yield shown
    shown._monitor.stop()
    for worker in (shown._opening, shown._looking, shown._reading):
        if worker is not None:
            worker.wait(5000)
    if shown.camera is not None:
        shown.camera.close()
    shown.deleteLater()


def _until(app, done, timeout=10.0):
    end = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def _open(app, window, role):
    _until(app, lambda: window._opening is None and window.role == role
           and window.camera is not None)


def test_it_opens_on_the_microscope_each_mock_device_its_own(app, window):
    _open(app, window, "microscope")
    assert window.device == DEVICES["microscope"]
    assert tuple(window.camera.resolution) == RESOLUTION
    assert {role: cameras.device_of(window.state, role)
            for role in cameras.ROLES} == DEVICES
    assert window.role_buttons["microscope"].isChecked()


def test_a_button_shows_that_camera_and_is_remembered(app, window,
                                                     tmp_path):
    _open(app, window, "microscope")
    window.role_buttons["upper"].click()
    _open(app, window, "upper")
    assert tuple(window.camera.resolution) == cameras.MODES["upper"]
    assert window.role_buttons["upper"].isChecked()
    assert not window.role_buttons["microscope"].isChecked()
    assert load_state().shown == "upper"


def test_a_click_on_another_cameras_picture_moves_nothing(app, window):
    _open(app, window, "microscope")
    window.role_buttons["lower"].click()
    _open(app, window, "lower")
    window._picture_clicked(800.0, 600.0)
    assert window._worker is None
    assert not window.calibrate_button.isEnabled()


def test_the_microscopes_device_given_to_the_upper_swaps_them(app, window):
    _open(app, window, "microscope")
    chooser = window.devices["upper"]
    chooser.setCurrentIndex(chooser.findText(DEVICES["microscope"]))
    window._device_chosen("upper")
    assert cameras.device_of(window.state, "upper") == DEVICES["microscope"]
    assert cameras.device_of(window.state, "microscope") == DEVICES["upper"]
    # The microscope shown is opened again, on its new device.
    _until(app, lambda: window._opening is None
           and window.device == DEVICES["upper"])
    assert window.devices["microscope"].currentText() == DEVICES["upper"]

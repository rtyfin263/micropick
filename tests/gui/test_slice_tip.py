"""Slice picking's tip is put on by hand: Manual tip on asks first and is
clickable only while the robot knows no tip is on; the ejects only while it
knows one is."""

import os
import time

import pytest

pytest.importorskip("PySide6", reason="the gui extra is not installed")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox        # noqa: E402

from micropick.slices.mock import mock_robot                   # noqa: E402
from micropick.slices.rig import Rig                           # noqa: E402
from micropick.slices.store import SliceState                  # noqa: E402
from micropick.slices.window import SliceWindow                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("MICROPICK_ROOT", str(tmp_path))
    rig = Rig(SliceState(deck={}), api=mock_robot(), mock=True)
    rig.new_session()
    shown = SliceWindow(rig)
    yield shown
    shown._monitor.stop()
    for worker in (shown._worker, shown._opening, shown._looking,
                   shown._reading):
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


def _free(app, window):
    _until(app, lambda: window._worker is None
           and not window.rig.lease.busy)
    window._refresh()


def _answer(monkeypatch, button):
    asked = []

    def question(*args, **kwargs):
        asked.append(args[1])
        return button

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def test_without_a_tip_only_manual_tip_on_is_clickable(app, window):
    _free(app, window)
    assert window.rig.tip.attached is False
    assert window.manual_tip_button.isEnabled()
    assert not window.drop_button.isEnabled()
    assert not window.trash_button.isEnabled()
    assert window.tip_line.text() == "No tip on."


def test_it_asks_and_then_the_ejects_are_clickable(app, window,
                                                   monkeypatch):
    _free(app, window)
    asked = _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    window.tip_length.setValue(60.0)
    window.manual_tip_button.click()
    assert asked == ["Is the manual tip on?"]
    _until(app, lambda: window.rig.tip.attached is True)
    _free(app, window)
    assert not window.manual_tip_button.isEnabled()
    assert window.drop_button.isEnabled()
    assert window.trash_button.isEnabled()
    assert window.tip_line.text() == "Manual tip on · 60.00 mm"


def test_canceled_nothing_is_told(app, window, monkeypatch):
    _free(app, window)
    _answer(monkeypatch, QMessageBox.StandardButton.Cancel)
    window.manual_tip_button.click()
    assert window._worker is None
    assert window.rig.tip.attached is False


def test_ejected_in_place_the_tip_is_gone(app, window, monkeypatch):
    _free(app, window)
    _answer(monkeypatch, QMessageBox.StandardButton.Yes)
    window.manual_tip_button.click()
    _until(app, lambda: window.rig.tip.attached is True)
    _free(app, window)
    window.drop_button.click()
    _until(app, lambda: window.rig.tip.attached is False)
    _free(app, window)
    assert window.manual_tip_button.isEnabled()
    assert not window.drop_button.isEnabled()

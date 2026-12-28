"""A robot session the robot will not start another over is stopped
first, and the robot is not waited for without end (2026-12-28: a Drop in
place the robot never finished held every button gray)."""

import pytest

from micropick.slices import rig as rig_module
from micropick.slices.rig import ROBOT_TIMEOUT_S, Rig, SliceRefused
from micropick.slices.store import SliceState


class _Api:
    BASE_URL = "http://robot:31950"
    HEADERS = {"opentrons-version": "3"}  # noqa: RUF012


class _Response:
    def __init__(self, status_code=201, text=""):
        self.status_code, self.text = status_code, text


def _rig(monkeypatch, statuses):
    """A Rig whose robot's current session goes through `statuses`, one a
    look; the stops posted are recorded."""
    rig = Rig(SliceState(deck={}), host="robot")
    seen = iter(statuses)
    monkeypatch.setattr(rig, "_current_run",
                        lambda: {"id": "r1", "status": next(seen)})
    posted = []

    def post(url, **kwargs):
        posted.append((url, kwargs["json"], kwargs["timeout"]))
        return _Response()

    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr(rig_module.time, "sleep", lambda _s: None)
    return rig, posted


def test_a_running_session_is_stopped_before_a_new_one(monkeypatch):
    rig, posted = _rig(monkeypatch, ["running", "stop-requested", "stopped"])
    rig._end_active_run(_Api())
    assert posted == [("http://robot:31950/runs/r1/actions",
                       {"data": {"actionType": "stop"}}, ROBOT_TIMEOUT_S)]


@pytest.mark.parametrize("status", ["idle", "stopped", "failed",
                                    "succeeded"])
def test_an_ended_or_idle_session_is_left_alone(monkeypatch, status):
    rig, posted = _rig(monkeypatch, [status])
    rig._end_active_run(_Api())
    assert posted == []


def test_a_session_that_does_not_stop_is_said(monkeypatch):
    rig, _posted = _rig(monkeypatch, ["running"] + ["stop-requested"] * 10**6)
    clock = iter(range(10**6))
    monkeypatch.setattr(rig_module.time, "monotonic", lambda: next(clock))
    with pytest.raises(SliceRefused, match="Switch the robot off and on"):
        rig._end_active_run(_Api())


def test_the_robot_is_not_waited_for_without_end():
    pytest.importorskip("opentrons_api")
    rig = Rig(SliceState(deck={}), host="169.254.0.1")
    assert rig._client().timeout == ROBOT_TIMEOUT_S

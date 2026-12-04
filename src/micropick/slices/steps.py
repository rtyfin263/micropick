"""Slice picking's steps, in the order of the work (SLICE_PLAN §9).

Connect › Deck › Tip › Work: a step's done mark and its first unmet need
come from the facts each time (`state`), never from a visit, so that a run
done by the program later can ask the same thing a person sees. A step
whose need is not met is dimmed under one sentence and a button to the step
that meets it. Work, the hand controls, is never done: it is where the
blocks will run.

The steps still to come (the surface heights, the tool calibration) are
added here, with their needs, as they are built. No Qt here.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Facts", "STEPS", "State", "TITLES", "first_open", "state"]

STEPS = ("connect", "deck", "tip", "work")
TITLES = {"connect": "Connect", "deck": "Deck", "tip": "Tip",
          "work": "Work"}


@dataclass(frozen=True)
class Facts:
    """What the steps are judged on, read from the rig as it is now."""

    connected: bool = False          # a robot session that takes commands
    tip_on: bool | None = None       # None: the robot's record not read
    calibrated: bool = False         # the microscope's map, for its device


@dataclass(frozen=True)
class State:
    done: bool
    # The first need not met: the sentence, and the step that meets it.
    need: str = ""
    need_step: str = ""


# What each step needs, in order: (fact met, sentence, step that meets it).
def _needs(step: str, facts: Facts) -> list[tuple[bool, str, str]]:
    connected = (facts.connected, "Connect the robot first.", "connect")
    if step in ("deck", "tip", "work"):
        return [connected]
    return []


def _done(step: str, facts: Facts) -> bool:
    if step == "connect":
        return facts.connected
    if step == "deck":
        # Step 2 adds the microscope's slot to this.
        return facts.connected
    if step == "tip":
        return facts.connected and facts.tip_on is True and facts.calibrated
    return False


def state(step: str, facts: Facts) -> State:
    unmet = next(((sentence, where) for met, sentence, where
                  in _needs(step, facts) if not met), ("", ""))
    return State(_done(step, facts), *unmet)


def first_open(facts: Facts) -> str:
    """The step a start opens on: the first not done."""
    return next((step for step in STEPS if not state(step, facts).done),
                STEPS[-1])

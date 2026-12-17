"""Slice picking's steps, in the order of the work (SLICE_PLAN §9).

Connect › Deck › Tip › Heights › Work: a step's done mark and its first unmet need
come from the facts each time (`state`), never from a visit, so that a run
done by the program later can ask the same thing a person sees. A step
whose need is not met is dimmed under one sentence and a button to the step
that meets it. Work, the hand controls, is never done: it is where the
blocks will run. Heights is optional (`OPTIONAL`): the typed heights hold
until measured, so Next is never gray there and a start never opens on it.

A step still to come is added here, with its needs, as it is built. No Qt
here.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "OPTIONAL",
    "STEPS",
    "TITLES",
    "TODO",
    "Facts",
    "State",
    "first_open",
    "state",
]

STEPS = ("connect", "deck", "tip", "heights", "work")
TITLES = {"connect": "Connect", "deck": "Deck", "tip": "Tip",
          "heights": "Heights", "work": "Work"}
OPTIONAL = ("heights",)


@dataclass(frozen=True)
class Facts:
    """What the steps are judged on, read from the rig as it is now."""

    connected: bool = False          # a robot session that takes commands
    tip_on: bool | None = None       # None: the robot's record not read
    calibrated: bool = False         # the microscope's map, for its device
    microscope_placed: bool = False  # the microscope's slot chosen (`deck`)
    deck_problem: str = ""           # the first of `deck.problems`
    surfaces_measured: bool = False  # `surface.all_measured`


@dataclass(frozen=True)
class State:
    done: bool
    # The first need not met: the sentence, and the step that meets it.
    need: str = ""
    need_step: str = ""
    # Beside a gray Next while no need is unmet: what is left to do here.
    todo: str = ""


# What is left to do on a step not done, its needs met.
TODO = {"connect": "Connect the robot.",
        "deck": "Put the microscope on the deck.",
        "tip": "Put the tip on and calibrate.",
        "heights": "Touch each surface with the tool."}


# What each step needs, in order: (fact met, sentence, step that meets it).
def _needs(step: str, facts: Facts) -> list[tuple[bool, str, str]]:
    connected = (facts.connected, "Connect the robot first.", "connect")
    if step in ("deck", "tip", "work"):
        return [connected]
    if step == "heights":
        return [connected,
                (facts.tip_on is True, "Put the tool on first.", "tip")]
    return []


def _done(step: str, facts: Facts) -> bool:
    if step == "connect":
        return facts.connected
    if step == "deck":
        return (facts.connected and facts.microscope_placed
                and not facts.deck_problem)
    if step == "tip":
        return facts.connected and facts.tip_on is True and facts.calibrated
    if step == "heights":
        return facts.connected and facts.surfaces_measured
    return False


def state(step: str, facts: Facts) -> State:
    unmet = next(((sentence, where) for met, sentence, where
                  in _needs(step, facts) if not met), ("", ""))
    done = _done(step, facts)
    todo = ("" if done or unmet[0] else
            facts.deck_problem if step == "deck" and facts.deck_problem
            else TODO.get(step, ""))
    return State(done, *unmet, todo)


def first_open(facts: Facts) -> str:
    """The step a start opens on: the first not done that is not
    optional."""
    return next((step for step in STEPS if step not in OPTIONAL
                 and not state(step, facts).done), STEPS[-1])

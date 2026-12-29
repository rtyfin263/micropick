"""Slice picking's pages, in the order of the work (SLICE_PLAN §9).

Four stages on the top bar: Setup › Plate › Slice › Picking. Setup is steps
of its own on a bar under it - Connect › Deck › Tip › Heights (the connection,
the deck and folders, the tool and the microscope's map, the surfaces); then
Plate (the plate aligned, a well tried), which can be done before the slice is
cut; then Slice (its first overview and numbering, dry), done as soon as the
slice is in the dish, water added once done, then Picking (the operator,
2026-12-28: a slice is worked on at once once cut).
Manual (the hand controls) is the bar's last tab, beside Picking, opened from
any page at any time and needing only the robot connected; it is no step and
never done. Dish (the dish moved and its shift measured) is on no bar
(`ASIDE`), opened from Picking while it is paused and going back to it.

A step's done mark and its first unmet need come from the facts each time
(`state`), never from a visit, so that a run done by the program later can
ask the same thing a person sees. A step whose need is not met is dimmed
under one sentence and a button to the step that meets it. Picking is never
done. Heights is optional (`OPTIONAL`): the typed heights hold until
measured, so Next is never gray there and a start never opens on it.

A step still to come is added here, with its needs, as it is built. No Qt
here.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ASIDE",
    "MANUAL",
    "OPTIONAL",
    "SETUP",
    "STAGES",
    "STEPS",
    "TITLES",
    "TODO",
    "Facts",
    "State",
    "first_open",
    "stage_of",
    "state",
]

SETUP = ("connect", "deck", "tip", "heights")
STEPS = (*SETUP, "plate", "slice", "picking")
STAGES = ("setup", "plate", "slice", "picking", "manual")
ASIDE = ("dish",)
MANUAL = "manual"
TITLES = {"connect": "Connect", "deck": "Deck", "tip": "Tip",
          "heights": "Heights", "slice": "Slice", "plate": "Plate",
          "picking": "Picking", "setup": "Setup", "dish": "Dish",
          "manual": "Manual"}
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
    numbered: bool = False           # the slice's lattice set, matched
    plate_aligned: bool = False      # the chosen plate's corners centered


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
        "heights": "Touch each surface with the tool.",
        "slice": "Take the first overview, match and find the grid.",
        "plate": "Center the plate's corner wells."}


def stage_of(step: str) -> str:
    """The top bar's stage a step is shown under."""
    if step in SETUP:
        return "setup"
    return "picking" if step in ASIDE else step   # Manual its own


# What each step needs, in order: (fact met, sentence, step that meets it).
def _needs(step: str, facts: Facts) -> list[tuple[bool, str, str]]:
    connected = (facts.connected, "Connect the robot first.", "connect")
    tool = (facts.tip_on is True, "Put the tool on first.", "tip")
    if step in ("deck", "tip", "manual"):
        return [connected]
    if step in ("heights", "slice", "plate"):
        return [connected, tool]
    if step in ("picking", *ASIDE):
        return [connected, tool,
                (facts.plate_aligned, "Align the plate first.", "plate"),
                (facts.numbered, "Number the slice first.", "slice")]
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
    if step == "slice":
        return facts.connected and facts.numbered
    if step == "plate":
        return facts.connected and facts.plate_aligned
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

"""The devices' surfaces, touched with the tool (SLICE_PLAN §9, step 4).

The microscope's surface is the slice's membrane, the lower camera's the
washing plate's bottom. Each is typed on the Heights card until measured
here: the tool is moved over it (`over`) at `ABOVE_MM` over the Z stored,
then lowered by hand in finer steps from one stage to the next (`STAGES`,
the main program's Dish bottom), each touch raising it by that stage's step,
and the Z read at the last touch is saved. With a tool on the robot's Z is the
tool's end, so the step needs the tool on.

Over the microscope the tool goes where the map puts the picture's middle, so
the touch is seen; elsewhere, or without a map, over its slot's center. A Z
more than `BIG_CHANGE_MM` from the one stored is asked about first: it is more
often the tool resting on something else. No Qt and no robot here.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..core.deck import slot_center
from . import deck

__all__ = [
    "ABOVE_MM",
    "BIG_CHANGE_MM",
    "STAGES",
    "ago",
    "all_measured",
    "big_change",
    "measured_at",
    "over",
    "surface",
]

# How high over the surface stored Move the tool stops: room for one stored a
# little low, and few presses down at the first stage's step.
ABOVE_MM = 10.0
BIG_CHANGE_MM = 3.0
# The stages the tool is lowered in: (title, step mm).
STAGES = (("Coarse", 1.0), ("Finer", 0.5), ("Finest", 0.1))


def surface(state, device: str) -> float:
    return float(getattr(state, f"{device}_surface_mm"))


def measured_at(state, device: str) -> datetime | None:
    """When the surface was last touched; None while it is as typed."""
    return getattr(state, f"{device}_surface_at")


def all_measured(state) -> bool:
    """Every device on the deck has its surface measured; False with none
    on the deck."""
    placed = [device for device in deck.DEVICES
              if deck.slot_of(state, device) is not None]
    return bool(placed) and all(measured_at(state, device) is not None
                                for device in placed)


def big_change(state, device: str, z: float) -> bool:
    return abs(float(z) - surface(state, device)) > BIG_CHANGE_MM


def over(state, device: str, pixel_map=None, size=None
         ) -> tuple[float, float]:
    """Where the tool goes over `device`'s surface: the picture's middle
    through the microscope's map, else its slot's center."""
    if device == deck.MICROSCOPE and pixel_map is not None and size:
        return tuple(float(v) for v in pixel_map.robot(size[0] / 2,
                                                       size[1] / 2))
    slot = deck.slot_of(state, device)
    if slot is None:
        raise ValueError(f"the {deck.NAMES[device].lower()} is on no slot")
    return tuple(float(v) for v in slot_center(slot))


def ago(when: datetime) -> str:
    """"today", "yesterday", "3 days ago"."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    days = (datetime.now(timezone.utc) - when).days
    if days <= 0:
        return "today"
    return "yesterday" if days == 1 else f"{days} days ago"

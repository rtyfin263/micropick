"""The devices' surfaces, touched with the tool (SLICE_PLAN §9, step 4).

The microscope's surface is the slice's membrane, the lower camera's the
washing plate's bottom. Each is typed on the Heights card until measured
here: the tool is moved over it (`over`) at `ABOVE_MM` over the Z stored,
then lowered by hand in finer steps from one stage to the next (`STAGES`,
the main program's Dish bottom), each touch raising it by that stage's step,
and the Z read at the last touch is saved.

Each surface is also a floor for a jog step over its device's slot (`floors`):
`MEASURED_BELOW_MM` under a surface measured, `TYPED_BELOW_MM` under one as
typed, which is trusted less. Room enough for a touch to reach the real one,
and never the deck under the microscope, which the robot does not know of.
Where the device's last Calibrate was made higher than the surface stored, its
Z is the surface taken (`reference`), for Move the tool too: the tool was seen
sharp there, and a typed surface is often the default, far under it.
The moves made by the program (a cut, the wash) go by their own heights. With a tool on the robot's Z is the
tool's end, so the step needs the tool on.

Over the microscope the tool goes where the map puts the picture's middle, so
the touch is seen; over the lower camera the pose stored for it, its lens
being off its slot's center; elsewhere, or without a map, over its slot's
center. A Z
more than `BIG_CHANGE_MM` from the one stored is asked about first: it is more
often the tool resting on something else. No Qt and no robot here.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ..core.deck import SLOT_HEIGHT, SLOT_WIDTH, slot_center
from ..workflows.motion import MODULE_MARGIN_MM
from . import deck

__all__ = [
    "ABOVE_MM",
    "BIG_CHANGE_MM",
    "MEASURED_BELOW_MM",
    "STAGES",
    "TYPED_BELOW_MM",
    "ago",
    "all_measured",
    "big_change",
    "calibrated_z",
    "floor",
    "floors",
    "measured_at",
    "over",
    "reference",
    "surface",
]

# How high over the surface stored Move the tool stops: room for one stored a
# little low, and few presses down at the first stage's step.
ABOVE_MM = 10.0
BIG_CHANGE_MM = 3.0
# How far under a device's surface a jog step may go: a touch's room, more
# under a surface only typed. The main program's limits under a bottom
# measured and a drawing's (`gui.pages.manual.under_the_bottom`).
MEASURED_BELOW_MM = 1.0
TYPED_BELOW_MM = 2.0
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
    through the microscope's map; over the lower camera the pose stored
    (`lower_camera_xy_mm`) while it lies in its slot; else the slot's
    center."""
    if device == deck.MICROSCOPE and pixel_map is not None and size:
        return tuple(float(v) for v in pixel_map.robot(size[0] / 2,
                                                       size[1] / 2))
    slot = deck.slot_of(state, device)
    if slot is None:
        raise ValueError(f"the {deck.NAMES[device].lower()} is on no slot")
    cx, cy = slot_center(slot)
    stored = getattr(state, "lower_camera_xy_mm", None)
    if device == deck.LOWER_CAMERA and stored is not None:
        x, y = (float(v) for v in stored)
        if abs(x - cx) <= SLOT_WIDTH / 2 and abs(y - cy) <= SLOT_HEIGHT / 2:
            return x, y
    return float(cx), float(cy)


def ago(when: datetime) -> str:
    """"today", "yesterday", "3 days ago"."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    days = (datetime.now(timezone.utc) - when).days
    if days <= 0:
        return "today"
    return "yesterday" if days == 1 else f"{days} days ago"


def calibrated_z(state, device: str) -> float | None:
    """The tool's Z at `device`'s last Calibrate (its map's), or None."""
    field = "map_z_mm" if device == deck.MICROSCOPE else "lower_map_z_mm"
    z = getattr(state, field, None)
    return None if z is None else float(z)


def reference(state, device: str) -> tuple[float, bool]:
    """The Z `device`'s surface is taken at, and whether it was measured:
    the surface stored, or the calibration's Z where that is higher."""
    z = surface(state, device)
    measured = measured_at(state, device) is not None
    calibrated = calibrated_z(state, device)
    if calibrated is not None and calibrated > z:
        return calibrated, True
    return z, measured


def floor(state, device: str) -> float:
    """The lowest Z a jog step may take the tool to over `device`."""
    z, measured = reference(state, device)
    return z - (MEASURED_BELOW_MM if measured else TYPED_BELOW_MM)


def floors(state) -> tuple:
    """The jog envelope's raised floors (`Limits.floors`) the devices on the
    deck add: over each one's slot, with the margin a deck module's has."""
    found = []
    half_x = SLOT_WIDTH / 2 + MODULE_MARGIN_MM
    half_y = SLOT_HEIGHT / 2 + MODULE_MARGIN_MM
    for device in deck.DEVICES:
        slot = deck.slot_of(state, device)
        if slot is None:
            continue
        cx, cy = slot_center(slot)
        found.append((cx - half_x, cy - half_y, cx + half_x, cy + half_y,
                      floor(state, device),
                      f"{deck.NAMES[device].lower()} in slot {slot}"))
    return tuple(found)

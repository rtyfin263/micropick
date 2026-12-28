"""The manual tip: a tool put on the pipette by hand, told to the robot.

The robot holds a tip only after a `pickUpTip` of its own: with a tip put on
by hand it holds none, and refuses to aspirate, dispense or blow out, and its
Z is the bare nozzle's, so the jog envelope lets the tool's end into the
deck. So once the operator says the tip is on, the robot is given a
`pickUpTip` (`Rig.register_manual_tip`) of a rack made here for the tool, its
well's offset putting the nozzle where it already is. The pick-up presses
down and comes back: the head is first taken straight up by that press
(`press_mm`, the pipette's own pick-up settings), so the press ends where
the tool stood and never under it. The operator asked for the head not to
go up to the travel height for this (2026-12-28).

How long the robot takes the tip to be is the rack's `tipLength` less an
overlap of the robot's own, which this program cannot know for a rack it
does not ship (`hardware.tips.nominal_tip_length`). So the rack is made at
the length asked plus the overlap seen last time (`SliceState.
manual_tip_overlap_mm`), and the robot's own length is read back after the
pick-up, and kept as the next time's overlap.

The rack's load name carries its `tipLength`, so a rack the robot session
still holds after a restart of this program is known again (`definition_of`).
No Qt and no robot here.
"""

from __future__ import annotations

import copy

import numpy as np

from ..config.labware import LabwareDefinition
from ..core.deck import slot_corner

__all__ = [
    "DEFAULT_LENGTH_MM",
    "DEFAULT_OVERLAP_MM",
    "LENGTH_RANGE_MM",
    "PREFIX",
    "PRESS_FALLBACK_MM",
    "PRESS_MARGIN_MM",
    "WELL",
    "definition",
    "definition_of",
    "is_manual",
    "pick_up_offset",
    "press_mm",
    "rack_tip_length",
]

# "96": the rack of all 96 wells. The one-well rack before it was named
# without, so a robot session that still holds it is never given this one
# under its name.
PREFIX = "micropick_manual_tip96_"
OLD_PREFIX = "micropick_manual_tip_"
NAMESPACE = "custom_beta"
WELL = "A1"
# The bench's tool as measured there (2026-12-28). A first guess, the
# robot's own length said after.
DEFAULT_LENGTH_MM = 47.6
DEFAULT_OVERLAP_MM = 7.47
LENGTH_RANGE_MM = (10.0, 120.0)
# How far the pick-up presses down, when the pipette's settings cannot be
# read: more than a GEN2 single's, so the press still ends over where the
# tool stood. And a margin over the settings' own.
PRESS_FALLBACK_MM = 20.0
PRESS_MARGIN_MM = 1.0

# The 300 µl tip rack's footprint and its 96 tips, A1 the one picked up. All
# 96 are made: the robot's software (8.3) records a pick-up's used tips only
# for a rack as dense as an SBS 96 one, and with a rack of A1 alone its
# pickUpTip pressed and came back, then failed in that record and was never
# finished, the robot answering nothing after (the bench, 2026-12-28:
# "wells_covered_dense ... less dense than an SBS 96 standard").
ROWS = "ABCDEFGH"
COLUMNS = 12
PITCH_MM = 9.0
_A1 = {"x": 14.38, "y": 74.24, "z": 5.19}
_ORDERING = [[f"{row}{column}" for row in ROWS]
             for column in range(1, COLUMNS + 1)]
_WELLS = {
    f"{row}{column}": {
        "depth": 59.3, "shape": "circular", "diameter": 5.23,
        "totalLiquidVolume": 300,
        "x": round(_A1["x"] + PITCH_MM * (column - 1), 2),
        "y": round(_A1["y"] - PITCH_MM * r, 2),
        "z": _A1["z"]}
    for column in range(1, COLUMNS + 1) for r, row in enumerate(ROWS)}
# Version 1 only: the robot wrapper loads every labware at version 1
# (`OpentronsAPI.load_labware`), so a rack of another version is never
# found ("Error loading labware...").
RACK_VERSION = 1
_RACK = {
    "schemaVersion": 2,
    "version": RACK_VERSION,
    "namespace": NAMESPACE,
    "metadata": {"displayName": "Manual tip", "displayCategory": "tipRack",
                 "displayVolumeUnits": "µL", "tags": []},
    "brand": {"brand": "micropick", "brandId": []},
    "parameters": {"format": "96Standard", "quirks": [], "isTiprack": True,
                   "isMagneticModuleCompatible": False},
    "ordering": _ORDERING,
    "cornerOffsetFromSlot": {"x": 0, "y": 0, "z": 0},
    "dimensions": {"xDimension": 127.76, "yDimension": 85.48,
                   "zDimension": 64.49},
    "wells": _WELLS,
    "groups": [{"metadata": {}, "wells": [w for col in _ORDERING
                                          for w in col]}],
}


def _value(fields: dict, name: str):
    field = fields.get(name) or {}
    value = field.get("value")
    return field.get("default") if value is None else value


def press_mm(fields: dict | None) -> float:
    """How far down a pick-up presses, the margin added: the deepest of its
    presses, each `pickUpIncrement` deeper than the one before, from the
    robot's pipette settings (`/settings/pipettes`, a pipette's "fields").
    `PRESS_FALLBACK_MM` when they say nothing of it."""
    if not fields:
        return PRESS_FALLBACK_MM
    try:
        distance = float(_value(fields, "pickUpDistance"))
        increment = float(_value(fields, "pickUpIncrement") or 0.0)
        presses = int(_value(fields, "pickUpPresses") or 1)
    except (TypeError, ValueError):
        return PRESS_FALLBACK_MM
    deepest = distance + increment * max(presses - 1, 0)
    if not 0.0 < deepest < 50.0:
        return PRESS_FALLBACK_MM
    return deepest + PRESS_MARGIN_MM


def rack_tip_length(length_mm: float, overlap_mm: float) -> float:
    """The rack's `tipLength` for the robot to hold `length_mm`, to 0.01."""
    return round(float(length_mm) + float(overlap_mm), 2)


def definition(tip_length_mm: float) -> LabwareDefinition:
    """The tool's rack, its `tipLength` `tip_length_mm` (whole, as a rack
    has it: `rack_tip_length`)."""
    tip_length_mm = round(float(tip_length_mm), 2)
    load_name = f"{PREFIX}{int(round(tip_length_mm * 100))}"
    data = copy.deepcopy(_RACK)
    data["parameters"]["loadName"] = load_name
    data["parameters"]["tipLength"] = tip_length_mm
    return LabwareDefinition(load_name=load_name, namespace=NAMESPACE,
                             version=RACK_VERSION, display_name="Manual tip",
                             ordering=copy.deepcopy(_ORDERING), data=data, source="local",
                             category="tipRack")


def is_manual(load_name: str) -> bool:
    return str(load_name).startswith((PREFIX, OLD_PREFIX))


def definition_of(load_name: str) -> LabwareDefinition | None:
    """The rack a load name of `definition` names, or None for another
    (the one-well rack's included)."""
    if not str(load_name).startswith(PREFIX):
        return None
    try:
        hundredths = int(load_name[len(PREFIX):])
    except ValueError:
        return None
    return definition(hundredths / 100)


def well_top(slot: int, offset=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Where the robot puts the rack's A1 top in `slot`, `offset` being the
    platform's there."""
    well = _RACK["wells"][WELL]
    x, y = slot_corner(slot)
    return (np.array((x + well["x"], y + well["y"],
                      well["z"] + well["depth"]))
            + np.asarray(offset, dtype=float))


def pick_up_offset(nozzle, slot: int, platform=(0.0, 0.0, 0.0)):
    """The pickUpTip well offset that puts the bare nozzle at `nozzle`: it
    is from the well's top."""
    return tuple(float(v) for v in
                 np.asarray(nozzle, dtype=float) - well_top(slot, platform))

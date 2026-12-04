"""The manual tip: a tool put on the pipette by hand, told to the robot.

The robot holds a tip only after a `pickUpTip` of its own: with a tip put on
by hand it holds none, and refuses to aspirate, dispense or blow out, and its
Z is the bare nozzle's, so the jog envelope lets the tool's end into the
deck. So once the operator says the tip is on, the robot is given a
`pickUpTip` done in the air (`Rig.register_manual_tip`): the head straight up
at its travel height, then a pickUpTip of a rack made here for the tool, its
well's offset putting the nozzle where it already is. The pick-up's press
goes down a little there, high over the deck, and touches nothing.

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

__all__ = ["DEFAULT_LENGTH_MM", "DEFAULT_OVERLAP_MM", "LENGTH_RANGE_MM",
           "PREFIX", "WELL", "definition", "definition_of", "is_manual",
           "pick_up_offset", "rack_tip_length"]

PREFIX = "micropick_manual_tip_"
NAMESPACE = "custom_beta"
WELL = "A1"
# The 300 µl tip's: the rack's tipLength 59.3 mm less the 7.47 mm overlap of
# its definition. A first guess, the robot's own length said after.
DEFAULT_LENGTH_MM = 51.83
DEFAULT_OVERLAP_MM = 7.47
LENGTH_RANGE_MM = (10.0, 120.0)

# The 300 µl tip rack's footprint and its first tip, which the robot needs
# to place the well; only A1 is made.
_RACK = {
    "schemaVersion": 2,
    "version": 1,
    "namespace": NAMESPACE,
    "metadata": {"displayName": "Manual tip", "displayCategory": "tipRack",
                 "displayVolumeUnits": "µL", "tags": []},
    "brand": {"brand": "micropick", "brandId": []},
    "parameters": {"format": "irregular", "quirks": [], "isTiprack": True,
                   "isMagneticModuleCompatible": False},
    "ordering": [[WELL]],
    "cornerOffsetFromSlot": {"x": 0, "y": 0, "z": 0},
    "dimensions": {"xDimension": 127.76, "yDimension": 85.48,
                   "zDimension": 64.49},
    "wells": {WELL: {"depth": 59.3, "shape": "circular", "diameter": 5.23,
                     "totalLiquidVolume": 300, "x": 14.38, "y": 74.24,
                     "z": 5.19}},
    "groups": [{"metadata": {}, "wells": [WELL]}],
}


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
                             version=1, display_name="Manual tip",
                             ordering=[[WELL]], data=data, source="local",
                             category="tipRack")


def is_manual(load_name: str) -> bool:
    return str(load_name).startswith(PREFIX)


def definition_of(load_name: str) -> LabwareDefinition | None:
    """The rack a load name of `definition` names, or None for another."""
    if not is_manual(load_name):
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

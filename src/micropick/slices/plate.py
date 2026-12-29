"""Where a plate actually lies, measured at each placement (SLICE_PLAN §9).

A plate is never put down exactly where its drawing says, and it is taken out
and put back: when full, or to look at it in the middle of the work. Going down
into a well on the drawing alone could put the needle into the wall. So each
placement is measured: the holder is centered over the plate's first well
(A1) and over its last (H12) by hand, just over the rim, and the two poses give
the plate's shift and turn on the deck (`fit`). Every well is then reached
through them (`target`), at the rim's height so measured plus the height asked.
The holder's offset from the axis is in the poses, so nothing else is added.

Two wells as far apart as the plate allows: the turn is read over 99 mm. Their
distance is checked against the drawing's (`SPACING_TOL_MM`): a well taken for
another, or the holder not over the middle, is refused, not used.

The wells are filled in the drawing's order (`definition.wells`, A1, B1, ...);
the next one is kept (`next_well`) so that a plate put back carries on where
it was. No Qt and no robot here.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.deck import slot_corner

__all__ = ["APPROACH_MM", "SPACING_TOL_MM", "Fit", "corners", "fit",
           "following", "nominal", "target"]

# The holder's two centerings may differ from the drawing's well spacing by
# this much: more is a mistake, not a plate.
SPACING_TOL_MM = 0.3
# Tool to A1 / H12 stops this far over the drawing's well top.
APPROACH_MM = 10.0


def corners(definition) -> tuple[str, str]:
    """The first and the last well: A1 and H12 on a 96-well plate."""
    return definition.ordering[0][0], definition.ordering[-1][-1]


def nominal(definition, slot: int, well: str) -> np.ndarray:
    """The well's middle on the deck as the drawing has it: its x and y from
    the slot's corner."""
    shape = definition.data["wells"][well]
    x0, y0 = slot_corner(slot)
    return np.array((x0 + float(shape["x"]), y0 + float(shape["y"])))


class Fit:
    """The plate's shift and turn: the axis's pose for the holder over a
    well's middle is R · nominal + t, at `rim_z` (the height centered at)."""

    def __init__(self, turn_deg: float, shift, rim_z: float,
                 spacing_error_mm: float):
        self.turn_deg = float(turn_deg)
        self.shift = np.asarray(shift, dtype=float)
        self.rim_z = float(rim_z)
        self.spacing_error_mm = float(spacing_error_mm)

    @property
    def rotation(self) -> np.ndarray:
        a = math.radians(self.turn_deg)
        return np.array(((math.cos(a), -math.sin(a)),
                         (math.sin(a), math.cos(a))))


def fit(first_nominal, first_pose, last_nominal, last_pose) -> Fit:
    """The turn and shift taking the drawing's two wells to the poses
    centered over them; raises ValueError when their distance is not the
    drawing's."""
    n0, n1 = (np.asarray(v, dtype=float)[:2]
              for v in (first_nominal, last_nominal))
    p0, p1 = (np.asarray(v, dtype=float) for v in (first_pose, last_pose))
    drawn, found = n1 - n0, p1[:2] - p0[:2]
    error = float(np.linalg.norm(found) - np.linalg.norm(drawn))
    if abs(error) > SPACING_TOL_MM:
        raise ValueError(
            f"The two wells are {np.linalg.norm(found):.2f} mm apart, "
            f"{np.linalg.norm(drawn):.2f} mm on the plate: center them "
            f"again.")
    turn = math.degrees(math.atan2(found[1], found[0])
                        - math.atan2(drawn[1], drawn[0]))
    turn = (turn + 180.0) % 360.0 - 180.0
    unfitted = Fit(turn, (0.0, 0.0), 0.0, error)
    rotation = unfitted.rotation
    # The shift that splits what is left between the two.
    shift = ((p0[:2] - rotation @ n0) + (p1[:2] - rotation @ n1)) / 2
    return Fit(turn, shift, (p0[2] + p1[2]) / 2, error)


def target(found: Fit, nominal_xy) -> np.ndarray:
    """The axis's x and y for the holder over a well of drawing
    `nominal_xy`."""
    return found.rotation @ np.asarray(nominal_xy, dtype=float) + found.shift


def following(definition, well: str) -> str | None:
    """The well after `well` in the filling order; None after the last."""
    wells = list(definition.wells)
    i = wells.index(well)
    return wells[i + 1] if i + 1 < len(wells) else None

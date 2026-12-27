"""Step 1 of a pick (SLICE_PLAN §9): before the cut, the cuts round the
cuboid looked at again, and the corner moved by what the slice drifted
since the grid was found.

The cells round the cuboid (`AROUND` cells each way of its middle) in the
picture the grid was found on are looked for in the picture now, within
`SEARCH_MM`, on the gradients: the cuts are what is there. It stays under
half a cuboid (0.125 mm for the 0.25 mm ones), so the cuts are never taken
for their neighbors one cell on. Only the shift is
taken; a turn is not made up for (the tool does not turn). Found worse than
`MIN_MATCH`, or with too little of it in view, nothing is cut: the grid is
to be found again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .overview import _edges, _gray, _peak

__all__ = ["AROUND", "MIN_MATCH", "SEARCH_MM", "Drift", "NotFound",
           "Target", "drift"]

AROUND = 1.5           # cells each way of the cuboid's middle: its neighbors
SEARCH_MM = 0.1        # the drift looked for, each way
MIN_MATCH = 0.5        # normalized correlation of the gradients


class NotFound(ValueError):
    """The cuboid's neighborhood is not in the picture now."""


@dataclass(frozen=True)
class Target:
    """The picture the grid was found on, the cuboid's cell in it (four
    corners, pixels) and the microscope's map, for `Rig.cut_free`."""
    frame: np.ndarray
    corners: tuple
    pixel_map: object


@dataclass(frozen=True)
class Drift:
    shift: tuple[float, float]           # pixels, now less then
    score: float


def drift(before: np.ndarray, now: np.ndarray, corners,
          mm_per_px: float) -> Drift:
    """Where the cuboid's neighborhood of `before` lies in `now`."""
    points = np.asarray(corners, dtype=float)
    middle = points.mean(axis=0)
    side = max(np.linalg.norm(points[1] - points[0]),
               np.linalg.norm(points[3] - points[0]))
    half = AROUND * side
    s = math.ceil(SEARCH_MM / mm_per_px)
    eb, ea = _edges(_gray(before)), _edges(_gray(now))
    h, w = eb.shape
    # What of the neighborhood is in view, the search's room kept round it.
    x0 = max(math.floor(middle[0] - half), s)
    y0 = max(math.floor(middle[1] - half), s)
    x1 = min(math.ceil(middle[0] + half), w - s)
    y1 = min(math.ceil(middle[1] + half), h - s)
    if x1 - x0 < side or y1 - y0 < side:
        raise NotFound("The cuboid is too near the picture's edge to look "
                       "at again.")
    template = eb[y0:y1, x0:x1]
    window = ea[y0 - s:y1 + s, x0 - s:x1 + s]
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(scores)
    if best < MIN_MATCH:
        raise NotFound("The cuts round the cuboid were not found again. "
                       "Find the grid again.")
    dx, dy = _peak(scores, bx, by)
    return Drift((float(bx + dx - s), float(by + dy - s)), float(best))

"""The height where the blade is sharpest under the microscope (SLICE_PLAN
§9, step 3a).

The map is made where the blade is sharp with no plate on the microscope:
through the dish's bottom that is the membrane's plane, where the blade cuts
to the bottom (the liquid is over the membrane, not between it and the lens,
so it changes nothing). Found by stepping the tool down through `RANGE_MM`
either side of where it stands and scoring each frame: the variance of the
Laplacian in a box about the blade's corner, which a blur lowers. The best
step and its two neighbors give a parabola, whose top is the height.

No Qt and no robot here: `Rig.focus` moves and reads.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["BOX_HALF_PX", "EDGE_BAND_PX", "RANGE_MM", "STEP_MM",
           "best_height", "blade_sharpness", "heights", "sharpness"]

RANGE_MM = 0.5                       # either side of where the tool stands
STEP_MM = 0.05
BOX_HALF_PX = 200                    # the box scored, about the corner
# The blade is scored on its edges only: the needle's mouth, 1 mm higher,
# stands beside the corner and would pull the focus toward its own.
EDGE_BAND_PX = 12


def heights(z: float, range_mm: float = RANGE_MM,
            step_mm: float = STEP_MM) -> list[float]:
    """The heights looked at, from the top down: one way, so the screw's
    play is the same at each."""
    count = round(2 * range_mm / step_mm)
    return [z + range_mm - i * step_mm for i in range(count + 1)]


def sharpness(frame: np.ndarray, around, half: int = BOX_HALF_PX) -> float:
    """The variance of the Laplacian in the box of `half` about `around`,
    cut to the frame."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    u, v = round(around[0]), round(around[1])
    box = gray[max(0, v - half):min(height, v + half),
               max(0, u - half):min(width, u + half)]
    if box.size == 0:
        return 0.0
    return float(cv2.Laplacian(box, cv2.CV_64F).var())


def blade_sharpness(frame: np.ndarray, corner,
                    half: int = BOX_HALF_PX) -> float:
    """The variance of the Laplacian on the blade's two edges near
    `corner` (a `corner.Corner`): pixels within `EDGE_BAND_PX` of either
    edge's line, in the box of `half` about the corner."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    u, v = round(corner.point[0]), round(corner.point[1])
    x0, y0 = max(0, u - half), max(0, v - half)
    box = gray[y0:min(height, v + half), x0:min(width, u + half)]
    if box.size == 0:
        return 0.0
    laplacian = cv2.Laplacian(box, cv2.CV_64F)
    ys, xs = np.mgrid[y0:y0 + box.shape[0], x0:x0 + box.shape[1]]
    near = np.zeros(box.shape, bool)
    for line in (corner.across, corner.up):
        near |= np.abs(line.distance(xs, ys)) < EDGE_BAND_PX
    if not near.any():
        return 0.0
    return float(laplacian[near].var())


def best_height(zs, scores) -> tuple[float, bool]:
    """The height of the sharpest frame, refined by a parabola through it
    and its neighbors, and whether it is inside the range (False: at an end,
    where the sharpest may lie past it)."""
    zs = np.asarray(zs, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if len(zs) == 0:
        raise ValueError("no heights")
    i = int(np.argmax(scores))
    if i == 0 or i == len(zs) - 1:
        return float(zs[i]), False
    z0, z1, z2 = zs[i - 1:i + 2]
    s0, s1, s2 = scores[i - 1:i + 2]
    curve = s0 - 2 * s1 + s2
    if curve >= 0:
        return float(z1), True
    # The top of the parabola, in steps from the middle one.
    shift = 0.5 * (s0 - s2) / curve
    return float(z1 + shift * (z2 - z0) / 2), True

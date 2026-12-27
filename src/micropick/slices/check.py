"""Was the cuboid picked up? The microscope's picture before the cut against
the one after the tool has risen (SLICE_PLAN §9, step 8), no tissue
recognized: only what changed, where.

Three places are looked at, each a polygon in the picture's pixels: the
cuboid's own cell, the spot it was dragged to (its cell moved by the drag)
and its neighbors. Before the cut the cell held the cuboid and the spot was
clear; after a pick-up both are clear. So:

- the cell changed, the spot and the neighbors not: picked up;
- the cell and the spot changed, the neighbors not: the cuboid lies where
  it was dragged, not taken in - aspirate again;
- anything else (the cell unchanged, a neighbor changed): for the operator.

A region's change is the mean absolute difference of the two pictures,
blurred, in its middle (`INNER`: the cut's edges and a drift of a few pixels
left out), less the whole picture's median difference (the light, the tool's
shadow high above). Changed is over `CHANGE_LEVEL` gray levels, a constant
until the bench says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "CHANGE_LEVEL",
    "INNER",
    "MISSED",
    "OTHER",
    "PICKED",
    "Regions",
    "Verdict",
    "change",
    "compare",
]

CHANGE_LEVEL = 12.0
INNER = 0.6
BLUR_PX = 5

PICKED, MISSED, OTHER = "picked", "missed", "other"


@dataclass(frozen=True)
class Regions:
    """The places looked at: the cuboid's cell, the spot it was dragged to,
    and its neighbors by name (each four corners in pixels)."""
    target: tuple
    spot: tuple
    neighbors: dict


@dataclass(frozen=True)
class Verdict:
    kind: str
    said: str


def _gray(frame: np.ndarray) -> np.ndarray:
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray.astype(np.float32), (0, 0), BLUR_PX)


def _mask(shape, polygon) -> np.ndarray:
    points = np.asarray(polygon, np.float32)
    middle = points.mean(axis=0)
    inner = middle + (points - middle) * INNER
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
    return mask.astype(bool)


def change(difference: np.ndarray, polygon, baseline: float) -> float:
    """The mean difference in the polygon's middle over the baseline; 0 for
    a polygon out of the picture."""
    mask = _mask(difference.shape, polygon)
    if not mask.any():
        return 0.0
    return float(difference[mask].mean()) - baseline


def compare(before: np.ndarray, after: np.ndarray, regions: Regions,
            name: str = "The cuboid") -> Verdict:
    """What the two pictures say of the pick-up (see the module)."""
    difference = np.abs(_gray(after) - _gray(before))
    baseline = float(np.median(difference))

    def changed(polygon) -> bool:
        return change(difference, polygon, baseline) > CHANGE_LEVEL

    moved = sorted(n for n, polygon in regions.neighbors.items()
                   if changed(polygon))
    if moved:
        return Verdict(OTHER, f"A neighbor changed too: {', '.join(moved)}.")
    if not changed(regions.target):
        return Verdict(OTHER, f"{name} looks still in place.")
    if changed(regions.spot):
        return Verdict(MISSED, f"{name} is still where it was dragged.")
    return Verdict(PICKED, f"{name} picked up.")

"""Dragging a cut cuboid out to a clear spot (SLICE_PLAN §9, the picking
actions, step 6). No Qt and no robot: where to, on the picture, which
`Rig.drag_out` moves the tool by through the map.

The tool, lifted a little after the cut, pushes the cuboid with the inner
sides of its blades, so it can only go between the across blade's way (left)
and the up blade's (up), the cell's own directions on the picture. The spot
is the nearest that:

- lies `reach_mm` (the needle's suction reach) from every cuboid left, so
  the aspirate takes this one alone;
- is reached with the cuboid's way and the blades' (`blade_mm` of each from
  the corner) crossing no cuboid left: the blades are long and stand under
  a cuboid's top while dragging;
- keeps the cuboid in the picture, to see it go into the needle.

Of spots as near, the one nearest the middle of the two ways. None is a
reason, and picking pauses for the operator.

The way there starts as a staircase, left then up then left, a small step
each, for `zigzag_mm` of way, then straight on (`zigzag`): pushed one way
only, a cuboid still held at its bottom was feared to be pulled out of
shape, and the two blades' pushes in turn to free it (the operator,
2026-12-28). The staircase stays within the way's own left and up, so it
ends on the straight way; a step it would take past a cuboid's clearance
drops it, the drag then straight.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["Drag", "Settings", "choose", "zigzag"]

# Ways tried between left and up, and the step along each, of a cuboid.
WAYS = 11
STEP_OF_SIZE = 0.125
# A spot this far, of a cuboid, from the picture's edge.
EDGE_OF_SIZE = 0.5
# A blade passes a cuboid left this far off it at least, mm.
BLADE_CLEAR_MM = 0.02


@dataclass(frozen=True)
class Settings:
    max_mm: float = 1.5
    reach_mm: float = 1.2
    speed_mm_s: float = 0.2
    blade_mm: float = 1.0
    zigzag_mm: float = 0.3
    zigzag_step_mm: float = 0.05


@dataclass(frozen=True)
class Drag:
    """The tool's corner from `start` by `shift` on the picture, pixels,
    through `path` (shifts from `start`, `shift` the last)."""

    start: tuple[float, float]
    shift: tuple[float, float]
    distance_mm: float
    path: tuple = ()


def zigzag(shift, across, up, step_px: float, length_px: float) -> list:
    """The way to `shift` (pixels): left (`across`) and up (`up`) in turn, a
    step of `step_px` each and no more of either than `shift` holds, for
    `length_px` of way, then straight to `shift`. Shifts from the start,
    `shift` the last."""
    shift = np.asarray(shift, dtype=float)
    across, up = np.asarray(across, float), np.asarray(up, float)
    # The shift in the two ways (they need not be square on the picture).
    a, b = np.linalg.solve(np.column_stack((across, up)), shift)
    a, b = max(float(a), 0.0), max(float(b), 0.0)
    path, at, done, gone = [], np.zeros(2), [0.0, 0.0], 0.0
    turn = 0
    if step_px > 0:
        while gone < length_px - 1e-9:
            which = turn % 2
            room = (a, b)[which] - done[which]
            other = (b, a)[which] - done[1 - which]
            turn += 1
            if room <= 1e-9:
                if other <= 1e-9:
                    break
                continue
            step = min(step_px, room, length_px - gone)
            done[which] += step
            gone += step
            at = at + (across, up)[which] * step
            path.append(at.copy())
    if not path or np.linalg.norm(path[-1] - shift) > 1e-6:
        path.append(shift)
    return [tuple(float(v) for v in p) for p in path]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _clearance(point, outlines) -> float:
    """The distance from `point` to the nearest outline, pixels; inside one
    is less than 0. Infinite with none."""
    if not outlines:
        return float("inf")
    p = (float(point[0]), float(point[1]))
    return min(-cv2.pointPolygonTest(o, p, True) for o in outlines)


def _segment_clearance(a, b, outlines, step_px: float) -> float:
    n = max(2, int(np.ceil(np.linalg.norm(np.subtract(b, a)) / step_px)) + 1)
    return min(_clearance(p, outlines) for p in np.linspace(a, b, n))


def choose(cell, left, size, mm_per_px: float, cuboid_mm: float,
           settings: Settings = Settings()) -> Drag | str:
    """Where `cell` (a `grid.Cell`, its corner the tool's) is dragged to,
    among the cells `left` (those still cuboids, not it), on a picture of
    `size`; or why nowhere."""
    corners = np.asarray(cell.corners, dtype=float)
    corner = corners[2]                               # bottom right
    across = _unit(corners[3] - corner)               # the way left
    up = _unit(corners[1] - corner)                   # the way up
    center = corners.mean(axis=0)
    outlines = [np.asarray(c.corners, np.float32) for c in left]
    px = 1.0 / mm_per_px
    half = cuboid_mm / 2.0 * px
    step = cuboid_mm * STEP_OF_SIZE * px
    edge = cuboid_mm * EDGE_OF_SIZE * px
    reach = settings.reach_mm * px
    blade = settings.blade_mm * px
    blade_clear = BLADE_CLEAR_MM * px
    width, height = size

    def blades_clear(at) -> bool:
        return all(_segment_clearance(at, at + way * blade, outlines, step)
                   > blade_clear for way in (across, up))

    found: list[tuple[float, float, np.ndarray]] = []
    for t in np.linspace(0.0, 1.0, WAYS):
        way = _unit((1.0 - t) * across + t * up)
        d = 0.0
        while d <= settings.max_mm * px + 1e-9:
            d += step
            shift = way * min(d, settings.max_mm * px)
            spot = center + shift
            if not (edge <= spot[0] <= width - edge
                    and edge <= spot[1] <= height - edge):
                break
            # The way so far: the cuboid's middle a half cuboid off any
            # left, and the blades clear, at this step.
            if (_clearance(spot, outlines) <= half
                    or not blades_clear(corner + shift)):
                break
            if _clearance(spot, outlines) >= reach:
                found.append((float(np.linalg.norm(shift)), abs(t - 0.5),
                              shift))
                break
            if d >= settings.max_mm * px:
                break
    if not found:
        return (f"No spot within {settings.max_mm:g} mm up and left is "
                f"{settings.reach_mm:g} mm from every cuboid left.")
    distance, _middle, shift = min(found, key=lambda f: (round(f[0], 6), f[1]))
    path = zigzag(shift, across, up, settings.zigzag_step_mm * px,
                  settings.zigzag_mm * px)
    # The staircase leaves the straight way by a step: checked as the way.
    for p in path[:-1]:
        p = np.asarray(p)
        if (_clearance(center + p, outlines) <= half
                or not blades_clear(corner + p)):
            path = [tuple(float(v) for v in shift)]
            break
    return Drag((float(corner[0]), float(corner[1])),
                (float(shift[0]), float(shift[1])), distance * mm_per_px,
                tuple(path))

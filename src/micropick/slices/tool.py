"""The tool's points from the robot's axis (SLICE_PLAN §9, step 3b).

The robot moves its axis: the pipette's, the nozzle's middle. What it has to
put over a cuboid or a well is a point of the tool: the L's corner (a cut),
the needle's mouth (a pick), the holder's middle (a well). Each is an offset
from the axis on the deck, in mm, found under the microscope:

- **the axis** (`find_nozzle`): with no tool on, the nozzle's end sharp in
  the middle of the picture, its round hole's middle and the robot's pose.
  Once for where the microscope stands: the lens's own, not the tool's.
- **the corner**: what `calibration` measures at each mounting. Its map
  M(pixel) is where the robot has to be for the corner to sit on a pixel;
  with the axis seen at q0 from the pose P0, the corner is c - b from the
  axis, where b is M's offset and c = P0 - A q0 (A, M's linear part, is the
  lens's and holds for any point of the head in the plane the map is of).
- **the needle** (`find_mouth`): its mouth, seen in that plane (lowered
  `NEEDLE_ABOVE_BLADE_MM` and focused), at pixel x from the pose P is
  M(x) - P from the corner. Measured again at each mounting, against the
  map of that mounting: the needle's play is all the 0.06 mm a 0.4 mm cuboid
  leaves in a 21G mouth.
- **the holder** (the printed pentagon round the blade's foot): bigger than
  the picture, so typed, measured once per print with a measuring
  microscope: its middle in the L's own axes (along the across blade from
  the corner, then square to it toward the up blade) and its radius.

A point in the L's own axes comes out the same at each mounting, which a
change is told by (`NEEDLE_CHANGE_MM`). Going into a well, the holder's
offset is what the robot's well offset takes (`well_offset`). Its fit in a well
is not checked: each holder is made smaller than the wells' opening. Each found point is in the middle of
the picture before it is used, as `limits` says. No Qt and no robot here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["MOUTH_MM", "NEEDLE_ABOVE_BLADE_MM", "NEEDLE_CHANGE_MM",
           "NOZZLE_HOLE_MM", "Round", "ToolPoints", "blade_axes",
           "corner_from_axis", "find_mouth", "find_nozzle", "find_round",
           "from_l", "in_l", "points", "well_offset"]

# The needle's mouth is this far over the blade's foot (the bench).
NEEDLE_ABOVE_BLADE_MM = 1.0
# The dark middle of the mouth as found: 21G, 0.514 mm inside, seen slanted
# (the bench photos: 0.75 to 0.86 mm round, 0.55 to 0.64 from round).
MOUTH_MM = (0.3, 1.1)
# The nozzle's hole: not yet seen on the bench, so wide.
NOZZLE_HOLE_MM = (0.3, 3.0)
# The needle moved this much in the L's axes since last time: said.
NEEDLE_CHANGE_MM = 0.05

# Of the picture's bright: what counts as dark, the first that finds one.
# Darker ones part the mouth from the needle's side, only a little lighter
# and joined to it but by the rim's thin light (the bench, 2026-12-28: at
# 0.08 one blob ran from the mouth to the picture's edge).
_DARK_FRACTIONS = (0.08, 0.06, 0.04, 0.02)
_MIN_DARK = 3
_MIN_ROUNDNESS = 0.4           # short axis over long
_MIN_FILL = 0.9                # of its ellipse
_MIN_SOLIDITY = 0.9


@dataclass(frozen=True)
class Round:
    """A dark round thing: its middle in pixels and its size in mm."""

    center: tuple[float, float]
    diameter_mm: float
    roundness: float


def find_round(frame: np.ndarray, mm_per_px: float, diameter_mm,
               near=None) -> Round | None:
    """The dark, round, whole blob of `diameter_mm` (low, high; the circle
    of its area) nearest `near`, else the middle of the picture. Not one
    the picture's edge cuts: its middle would be wrong."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    bright = float(np.percentile(gray, 95))
    for fraction in _DARK_FRACTIONS:
        found = _rounds(gray, max(_MIN_DARK, fraction * bright), mm_per_px,
                        diameter_mm)
        if found:
            break
    else:
        return None
    height, width = gray.shape
    toward = np.asarray(near if near is not None else (width / 2, height / 2),
                        dtype=float)
    return min(found, key=lambda r: float(np.hypot(*(np.asarray(r.center)
                                                     - toward))))


def _rounds(gray, dark: float, mm_per_px: float, diameter_mm) -> list:
    """The dark, round, whole blobs under `dark` of `diameter_mm`."""
    mask = (gray < dark).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    height, width = gray.shape
    low, high = diameter_mm
    found = []
    for contour in contours:
        if len(contour) < 20:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue
        area = cv2.contourArea(contour)
        diameter = 2.0 * math.sqrt(area / math.pi) * mm_per_px
        if not low <= diameter <= high:
            continue
        (cx, cy), (a, b), _angle = cv2.fitEllipse(contour)
        if min(a, b) <= 0:
            continue
        roundness = min(a, b) / max(a, b)
        fill = area / (math.pi * a * b / 4.0)
        solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(contour)))
        if (roundness < _MIN_ROUNDNESS or fill < _MIN_FILL
                or solidity < _MIN_SOLIDITY):
            continue
        found.append(Round((float(cx), float(cy)), float(diameter),
                           float(roundness)))
    return found


def find_mouth(frame, mm_per_px: float, near=None) -> Round | None:
    return find_round(frame, mm_per_px, MOUTH_MM, near)


def find_nozzle(frame, mm_per_px: float, near=None) -> Round | None:
    return find_round(frame, mm_per_px, NOZZLE_HOLE_MM, near)


def _linear(matrix) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(matrix, dtype=float).reshape(2, 3)
    return m[:, :2], m[:, 2]


def corner_from_axis(matrix, axis_pixel, axis_pose) -> np.ndarray:
    """The corner's offset from the axis, mm on the deck: c - b."""
    linear, offset = _linear(matrix)
    c = np.asarray(axis_pose[:2], dtype=float) - linear @ np.asarray(
        axis_pixel, dtype=float)
    return c - offset


def blade_axes(matrix, across_px, up_px) -> tuple[np.ndarray, np.ndarray]:
    """The L's own axes on the deck, unit vectors: x along the across blade
    from the corner, y square to it toward the up blade."""
    linear, _ = _linear(matrix)
    x = linear @ np.asarray(across_px, dtype=float)
    x /= np.linalg.norm(x)
    up = linear @ np.asarray(up_px, dtype=float)
    y = up - (up @ x) * x
    y /= np.linalg.norm(y)
    return x, y


def in_l(offset, axes) -> tuple[float, float]:
    """A deck offset from the corner in the L's axes."""
    x, y = axes
    offset = np.asarray(offset, dtype=float)
    return float(offset @ x), float(offset @ y)


def from_l(point, axes) -> np.ndarray:
    """A point in the L's axes as a deck offset from the corner."""
    x, y = axes
    return point[0] * x + point[1] * y


@dataclass(frozen=True)
class ToolPoints:
    """Each point's offset from the axis on the deck, mm, None while not
    known, and the across blade's turn from the deck's X, degrees."""

    corner: np.ndarray | None
    needle: np.ndarray | None
    holder: np.ndarray | None
    blade_deg: float | None


def points(state) -> ToolPoints:
    """What the stored measurements give now: the axis must be of the
    map's camera, the needle of this map (this mounting)."""
    matrix = state.matrix
    if matrix is None or state.blade_across_px is None:
        return ToolPoints(None, None, None, None)
    axes = blade_axes(matrix, state.blade_across_px, state.blade_up_px)
    blade_deg = math.degrees(math.atan2(axes[0][1], axes[0][0]))
    corner = None
    if (state.axis_pixel is not None and state.axis_device == state.map_device
            and tuple(state.axis_resolution or ())
            == tuple(state.map_resolution or ())):
        corner = corner_from_axis(matrix, state.axis_pixel, state.axis_pose)
    needle = holder = None
    if corner is not None:
        if (state.needle_in_l_mm is not None
                and state.needle_map_at == state.map_measured_at):
            needle = corner + from_l(state.needle_in_l_mm, axes)
        if state.holder_in_l_mm is not None:
            holder = corner + from_l(state.holder_in_l_mm, axes)
    return ToolPoints(corner, needle, holder, blade_deg)


def needle_from_corner(state) -> np.ndarray | None:
    """The needle's mouth from the corner on the deck, mm: what needs no
    axis. None while it is not measured against this map."""
    if (state.matrix is None or state.blade_across_px is None
            or state.needle_in_l_mm is None
            or state.needle_map_at != state.map_measured_at):
        return None
    axes = blade_axes(state.matrix, state.blade_across_px, state.blade_up_px)
    return from_l(state.needle_in_l_mm, axes)


def well_offset(holder) -> tuple[float, float]:
    """The x and y of the robot's well offset that put the holder's middle,
    `holder` mm from the axis, over a well's: the axis goes the other way."""
    return -float(holder[0]), -float(holder[1])


"""The L tool's corner in the microscope's picture (SLICE_PLAN §9, step 3a).

The tool's blade, seen from below, is an L: one edge across the picture,
one up it, both straight and sharp, against the bright window of the
microscope's light and the dark beyond. Its point for the map is where the
two edges' lines cross, which stays put where the corner itself is chipped
or blurred: on the bench photos the two edges stop short of each other.

How it is found: Canny edges, then the strongest straight line in each of
two bands of direction (`BAND_DEG` from the picture's axes), each refitted
to the edge pixels along it. Either way round, mirrored or not: nothing here
says which side of a line the blade is on. A pair is refused

- when the lines are not near a right angle (`MIN_ANGLE_DEG`: the bench
  photos give 86 to 87 degrees),
- when the crossing is off the picture,
- when an edge is soft (`MIN_SHARPNESS`): the light's window has an edge
  across and one up too, blurred, and with no blade in the picture it is
  what the lines land on.

What this cannot see, the calibration does: a corner found on something
that does not move gives four near-equal pixels, and `calibration.judge`
refuses that map. Measured on the bench photos (tests/slices/data); the
limits are constants, to be set again on the bench. No Qt and no robot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "BAND_DEG",
    "MIN_ANGLE_DEG",
    "MIN_SHARPNESS",
    "Corner",
    "Line",
    "corner_refusal",
    "find_corner",
]

BAND_DEG = 15.0                      # how far an edge may turn from an axis
MIN_ANGLE_DEG = 80.0                 # between the two edges
MIN_SHARPNESS = 0.16                 # the blade 0.18 to 0.6, the light 0.14
MIN_SUPPORT_PX = 150                 # edge pixels on a line

_CANNY = (40, 120)
_FIT_PX = 2.0                        # edge pixels this near a line refit it
_SAMPLE_FROM_CORNER_PX = (50, 400)   # where an edge's sharpness is looked at
_PROFILE_HALF_PX = 12
_MIN_CONTRAST = 20


@dataclass(frozen=True)
class Line:
    """x cos(theta) + y sin(theta) = rho, in pixels and radians."""

    rho: float
    theta: float
    support: int = 0

    @property
    def normal(self) -> np.ndarray:
        return np.array((math.cos(self.theta), math.sin(self.theta)))

    @property
    def direction(self) -> np.ndarray:
        return np.array((-math.sin(self.theta), math.cos(self.theta)))

    def distance(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return xs * math.cos(self.theta) + ys * math.sin(self.theta) - self.rho


@dataclass(frozen=True)
class Corner:
    """Where the across and the up edge cross, and how they lie."""

    across: Line
    up: Line
    point: tuple[float, float]
    sharpness: tuple[float, float]   # across, up
    # Unit vectors from the corner along each edge, into the blade: the
    # tool's own axes on the picture (`tool`). None when not looked at.
    across_out: tuple[float, float] | None = None
    up_out: tuple[float, float] | None = None

    @property
    def angle_deg(self) -> float:
        """Between the two edges' lines, 0 to 90."""
        cosine = float(abs(self.across.direction @ self.up.direction))
        return math.degrees(math.acos(min(1.0, cosine)))

    @property
    def tilt_deg(self) -> float:
        """How far the across edge turns from the picture's x axis."""
        dx, dy = self.across.direction
        tilt = math.degrees(math.atan2(dy, dx))
        return (tilt + 90.0) % 180.0 - 90.0


def _gray(frame: np.ndarray) -> np.ndarray:
    return frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)


def _strongest(edges: np.ndarray, bands) -> Line | None:
    """The line with most votes whose normal lies in one of `bands`
    (degrees, in [0, 180])."""
    found = []
    for low, high in bands:
        lines = cv2.HoughLines(edges, 1, np.pi / 1440, 60,
                               min_theta=math.radians(low),
                               max_theta=math.radians(high))
        if lines is None:
            continue
        lines = np.asarray(lines).reshape(-1, np.asarray(lines).shape[-1])
        if len(lines):
            found.append(Line(float(lines[0][0]), float(lines[0][1])))
    if not found:
        return None
    ys, xs = np.nonzero(edges)
    return max(found, key=lambda line: int(np.sum(
        np.abs(line.distance(xs, ys)) < _FIT_PX)))


def _refit(edges: np.ndarray, line: Line) -> Line:
    """`line` fitted again by least squares to the edge pixels along it."""
    ys, xs = np.nonzero(edges)
    near = np.abs(line.distance(xs, ys)) < _FIT_PX
    if near.sum() < 2:
        return Line(line.rho, line.theta, int(near.sum()))
    points = np.column_stack((xs[near], ys[near])).astype(np.float32)
    vx, vy, x0, y0 = np.asarray(cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01,
                                            0.01)).ravel()
    theta = math.atan2(vx, -vy)          # the normal of (vx, vy)
    if abs(((theta - line.theta + math.pi / 2) % math.pi) - math.pi / 2) \
            > math.radians(5):
        return Line(line.rho, line.theta, int(near.sum()))
    normal = np.array((math.cos(theta), math.sin(theta)))
    if normal @ line.normal < 0:
        theta += math.pi
        normal = -normal
    return Line(float(normal @ (x0, y0)), theta, int(near.sum()))


def _crossing(a: Line, b: Line) -> np.ndarray | None:
    matrix = np.array((a.normal, b.normal))
    if abs(np.linalg.det(matrix)) < 1e-6:
        return None
    return np.linalg.solve(matrix, (a.rho, b.rho))


def _sharpness(gray: np.ndarray, line: Line, corner: np.ndarray) -> float:
    """How steep the edge is for its contrast, along `line` either side of
    the corner: the largest step across it over the range across it. A sharp
    edge makes its range in a pixel or two, a blurred one over many."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    height, width = smooth.shape
    offsets = np.arange(-_PROFILE_HALF_PX, _PROFILE_HALF_PX + 1)
    best = 0.0
    for side in (1, -1):
        values = []
        for t in range(*_SAMPLE_FROM_CORNER_PX, 10):
            middle = corner + line.direction * side * t
            points = middle + np.outer(offsets, line.normal)
            xs = np.rint(points[:, 0]).astype(int)
            ys = np.rint(points[:, 1]).astype(int)
            if (xs.min() < 0 or ys.min() < 0 or xs.max() >= width
                    or ys.max() >= height):
                continue
            profile = smooth[ys, xs]
            contrast = float(profile.max() - profile.min())
            if contrast > _MIN_CONTRAST:
                values.append(float(np.abs(np.diff(profile)).max())
                              / contrast)
        if values:
            best = max(best, float(np.median(values)))
    return best


def _outward(edges: np.ndarray, line: Line, corner: np.ndarray
             ) -> tuple[float, float]:
    """The unit vector along `line` from `corner` toward the side its edge
    pixels lie on: the blade's side."""
    ys, xs = np.nonzero(edges)
    near = np.abs(line.distance(xs, ys)) < _FIT_PX
    along = ((xs[near] - corner[0]) * line.direction[0]
             + (ys[near] - corner[1]) * line.direction[1])
    sign = 1.0 if np.median(along) >= 0 else -1.0
    return tuple(float(v) for v in line.direction * sign)


def find_corner(frame: np.ndarray) -> Corner | None:
    """The L's corner in `frame` (BGR or gray), or None when there is no
    such L in it."""
    return _look(frame)[0]


def corner_refusal(frame: np.ndarray) -> str:
    """Why `find_corner` finds no corner in `frame`, for the log, or "".
    Calibrate lost the blade at a point with no word of why (the bench,
    2026-12-28)."""
    return _look(frame)[1]


def _look(frame: np.ndarray) -> tuple[Corner | None, str]:
    gray = _gray(frame)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), *_CANNY)
    band = BAND_DEG
    up = _strongest(edges, ((0.0, band), (180.0 - band, 180.0)))
    across = _strongest(edges, ((90.0 - band, 90.0 + band),))
    if up is None or across is None:
        missing = " and ".join(name for name, line in
                               (("up", up), ("across", across))
                               if line is None)
        return None, f"no {missing} edge"
    up, across = _refit(edges, up), _refit(edges, across)
    if min(up.support, across.support) < MIN_SUPPORT_PX:
        return None, (f"edges too short: up {up.support:.0f} px, across "
                      f"{across.support:.0f} px, {MIN_SUPPORT_PX} needed")
    point = _crossing(across, up)
    if point is None:
        return None, "the edges do not cross"
    height, width = gray.shape
    if not (0 <= point[0] < width and 0 <= point[1] < height):
        return None, (f"the edges cross outside the picture, at "
                      f"({point[0]:.0f}, {point[1]:.0f})")
    sharpness = (_sharpness(gray, across, point), _sharpness(gray, up, point))
    corner = Corner(across, up, (float(point[0]), float(point[1])), sharpness,
                    _outward(edges, across, point), _outward(edges, up, point))
    where = f"at ({point[0]:.0f}, {point[1]:.0f})"
    if corner.angle_deg < MIN_ANGLE_DEG:
        return None, (f"edges {corner.angle_deg:.1f}° apart {where}, "
                      f"{MIN_ANGLE_DEG:g} needed")
    if min(sharpness) < MIN_SHARPNESS:
        return None, (f"edges soft {where}: across {sharpness[0]:.2f}, up "
                      f"{sharpness[1]:.2f}, {MIN_SHARPNESS} needed")
    return corner, ""

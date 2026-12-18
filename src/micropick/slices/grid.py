"""The grid a slice was chopped into, in the microscope's picture (SLICE_PLAN
§5, block 1).

A slice is chopped by hand into cuboids, mostly 0.4 mm, sometimes 0.25 mm
(`PITCHES_MM`; any other is typed). The cuts are two families of nearly
parallel lines, thin, dark or bright, at about that pitch. By hand, so a
family's lines are not evenly spaced and the two families need not cross
square: the corner angle is a setting (`DEFAULT_CORNER_DEG`), typed to make
the grid fit; what the picture gives is said beside it (`Grid.measured_deg`),
never used on its own.

How it is found: the thin lines kept (the gray less its blur, either sign),
then for each direction the picture projected onto that direction's normal.
Lines of that direction at the pitch make the profile periodic: the
direction whose profile has the strongest period near the pitch is one
family's. The other family is at the corner angle from it. Each family's
period and phase put its lines, and each line is then looked for on its own
near there (by hand they wander). A cell is between two neighboring lines of
each family, its corners where they cross, kept when all four are in the
picture.

Rows are numbered from the top, columns from the left, of the picture as
shown (mirrored as the notebook had it). The corner angle is the cells' at
their top left, between the rows' lines going right and the columns' going
down. No Qt and no robot here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

__all__ = [
    "BENCH_MM_PER_PX",
    "DEFAULT_CORNER_DEG",
    "DEFAULT_PITCH_MM",
    "PITCHES_MM",
    "Cell",
    "Family",
    "Grid",
    "GridNotFound",
    "find_grid",
]

PITCHES_MM = (0.4, 0.25)
DEFAULT_PITCH_MM = 0.4
DEFAULT_CORNER_DEG = 90.0
# The map's scale on the bench (2026-12-07): the pitch in pixels before a
# map is made.
BENCH_MM_PER_PX = 0.00381

PITCH_TOL = 0.25            # the period looked for within this of the pitch
LINE_SNAP = 0.3             # a line looked for this much of a pitch about
                            # where the period puts it
CELL_TOL = 0.4              # neighbors this far from the pitch bound no cell
MEASURE_DEG = 8.0           # the other family looked for this far about
                            # the corner angle, to say what the picture gives
# The period's amplitude over the mean of the lines' picture: 0.28 to 0.32
# on the drawn slices, 0.03 with no cuts or across them.
MIN_CONTRAST = 0.1
MIN_LINE = 0.35             # a line's peak, of the family's median peak
MIN_LINES = 2

_COARSE_PX = 16.0           # the pitch in pixels for the direction search
_FINE_SCALE = 0.5           # the picture's scale for refining
_COARSE_STEP_DEG = 0.5
_FINE_HALF_DEG = 1.0
_FINE_STEP_DEG = 0.05


class GridNotFound(ValueError):
    """No grid in the picture: the words say what was missing. When the
    cuts cross at another angle than the one set, `measured_deg` is it."""

    def __init__(self, words: str, measured_deg: float | None = None):
        super().__init__(words)
        self.measured_deg = measured_deg


@dataclass(frozen=True)
class Family:
    """Lines of one direction: angle_deg from the picture's x axis toward
    its y (down), each line x cos(n) + y sin(n) = offset, n the normal at
    normal_deg (down for the rows, right for the columns), offsets
    ascending: from the top, or from the left."""

    angle_deg: float
    normal_deg: float
    offsets: tuple[float, ...]
    pitch_px: float
    contrast: float

    @property
    def normal(self) -> np.ndarray:
        a = math.radians(self.normal_deg)
        return np.array((math.cos(a), math.sin(a)))


@dataclass(frozen=True)
class Cell:
    """One cuboid: row and column from 1, its four corners (top left, top
    right, bottom right, bottom left) and its middle, in pixels."""

    row: int
    col: int
    corners: tuple[tuple[float, float], ...]

    @property
    def center(self) -> tuple[float, float]:
        xs, ys = zip(*self.corners)
        return (sum(xs) / 4.0, sum(ys) / 4.0)

    @property
    def name(self) -> str:
        return f"R{self.row}C{self.col}"


@dataclass(frozen=True)
class Grid:
    rows: Family                 # lines across: they part the rows
    cols: Family                 # lines down: they part the columns
    corner_deg: float            # as used: the setting
    measured_deg: float | None   # what the picture gives, None if unclear
    cells: tuple[Cell, ...]
    mm_per_px: float

    @property
    def shape(self) -> tuple[int, int]:
        """Rows and columns of whole cells."""
        if not self.cells:
            return (0, 0)
        return (max(c.row for c in self.cells), max(c.col for c in self.cells))

    @property
    def pitch_mm(self) -> tuple[float, float]:
        """The rows' and the columns' spacing, mm (square to the lines)."""
        return (self.rows.pitch_px * self.mm_per_px,
                self.cols.pitch_px * self.mm_per_px)

    def cell(self, name: str) -> Cell | None:
        return next((c for c in self.cells if c.name == name), None)


# -- the picture's thin lines and their profiles ------------------------------

def _lines(gray: np.ndarray, pitch_px: float) -> np.ndarray:
    """The thin lines, dark or bright: |gray - blur|, the blur a sixth of
    the pitch, so a cuboid's own shading is mostly gone."""
    sigma = max(1.0, pitch_px / 6.0)
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return np.abs(gray - blur)


@lru_cache(maxsize=4)
def _coords(shape) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return xs, ys


def _profile(response: np.ndarray, normal_deg: float):
    """The mean of `response` along lines square to `normal_deg`, per pixel
    of offset, and the offset of its first bin. Bins seen by few pixels (at
    the picture's corners) are left out."""
    xs, ys = _coords(response.shape)
    a = math.radians(normal_deg)
    t = xs * math.cos(a) + ys * math.sin(a)
    low = float(t.min())
    index = np.floor(t - low).astype(np.int64).ravel()
    sums = np.bincount(index, weights=response.ravel())
    counts = np.bincount(index)
    keep = counts >= 0.5 * counts.max()
    first = int(np.argmax(keep))
    last = len(keep) - int(np.argmax(keep[::-1]))
    profile = sums[first:last] / np.maximum(counts[first:last], 1)
    return profile, low + first


def _period(profile: np.ndarray, pitch_px: float):
    """The strongest period within `PITCH_TOL` of the pitch: (period in
    bins, its amplitude, the phase of its first line). None when the
    profile is too short for two periods.

    Lines square to the profile are sharp in it and give the largest
    amplitude; turned a little, they are smeared. (Not the peak over the
    spectrum's median: smearing takes the harmonics away and lowers the
    median more than the peak.)"""
    n = len(profile)
    if n < 2 * pitch_px:
        return None
    centered = (profile - profile.mean()) * np.hanning(n)
    size = 1 << math.ceil(math.log2(n * 8))     # padded: finer bins
    spectrum = np.abs(np.fft.rfft(centered, size))
    freqs = np.fft.rfftfreq(size)
    band = ((freqs >= 1.0 / (pitch_px * (1 + PITCH_TOL)))
            & (freqs <= 1.0 / (pitch_px * (1 - PITCH_TOL))))
    if not band.any():
        return None
    k = int(np.flatnonzero(band)[np.argmax(spectrum[band])])
    amplitude = float(spectrum[k] / np.hanning(n).sum())
    period = 1.0 / freqs[k]
    # The phase: where cos(2 pi (t - phase) / period) peaks.
    t = np.arange(n)
    z = np.sum(centered * np.exp(-2j * math.pi * t / period))
    phase = (-np.angle(z) / (2 * math.pi) * period) % period
    return period, amplitude, phase


def _score(response: np.ndarray, angle_deg: float, pitch_px: float) -> float:
    """Lines at `angle_deg`: their period's amplitude over the mean of
    `response`."""
    profile, _ = _profile(response, angle_deg + 90.0)
    found = _period(profile, pitch_px)
    mean = float(response.mean()) or 1e-9
    return 0.0 if found is None else found[1] / mean


def _best_angle(response, pitch_px, angles) -> tuple[float, float]:
    """The angle of the largest contrast, and that contrast."""
    scores = [_score(response, a, pitch_px) for a in angles]
    i = int(np.argmax(scores))
    return float(angles[i]), float(scores[i])


# -- the grid -----------------------------------------------------------------

def _family(response: np.ndarray, angle_deg: float, normal_deg: float,
            pitch_px: float, scale: float) -> Family | None:
    """The lines of one direction in `response` (at `scale` of the
    picture), in the picture's pixels."""
    profile, low = _profile(response, normal_deg)
    found = _period(profile, pitch_px)
    if found is None:
        return None
    period, amplitude, phase = found
    snap = LINE_SNAP * period

    def walk(follow: float) -> list[tuple[float, float]]:
        """Each line's peak near where the period puts it; the next looked
        for from a peak at least `follow` high (by hand the spacing
        wanders, and the error would add up), else from the period."""
        peaks = []
        position = phase
        while position - snap > 0:
            position -= period
        while position < len(profile):
            a = max(0, int(position - snap))
            b = min(len(profile), int(position + snap) + 1)
            if b - a >= 3:
                i = a + int(np.argmax(profile[a:b]))
                if 0 < i < len(profile) - 1:
                    # The peak to a part of a bin, on a parabola.
                    y0, y1, y2 = profile[i - 1:i + 2]
                    bend = y0 - 2 * y1 + y2
                    step = 0.5 * (y0 - y2) / bend if bend < 0 else 0.0
                    peaks.append((i + step, float(y1)))
                    if y1 >= follow:
                        position = i + step
            position += period
        return peaks

    floor = float(np.median(profile))
    first = walk(math.inf)
    if not first:
        return None
    typical = float(np.median([h for _, h in first])) - floor
    if typical <= 0:
        return None
    least = floor + MIN_LINE * typical
    kept = [p for p, h in walk(least) if h >= least]
    # One line per place: two peaks within half a pitch keep the first.
    offsets: list[float] = []
    for p in kept:
        if not offsets or p - offsets[-1] > 0.5 * period:
            offsets.append(p)
    # A pixel of the small picture is the middle of 1 / scale of the
    # picture's: x = (x_small + 0.5) / scale - 0.5.
    n = math.radians(normal_deg)
    half = 0.5 * (math.cos(n) + math.sin(n))
    return Family(angle_deg=angle_deg, normal_deg=normal_deg,
                  offsets=tuple((low + p + half) / scale - half
                                for p in offsets),
                  pitch_px=period / scale,
                  contrast=amplitude / (float(response.mean()) or 1e-9))


def _crossing(a: Family, i: int, b: Family, j: int):
    na, nb = a.normal, b.normal
    m = np.array((na, nb))
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    return tuple(np.linalg.solve(m, (a.offsets[i], b.offsets[j])))


def _cells(rows: Family, cols: Family, size) -> tuple[Cell, ...]:
    width, height = size

    def bounded(f: Family):
        return [i for i in range(len(f.offsets) - 1)
                if abs(f.offsets[i + 1] - f.offsets[i] - f.pitch_px)
                <= CELL_TOL * f.pitch_px]

    cells = []
    row_pairs, col_pairs = bounded(rows), bounded(cols)
    for i in row_pairs:
        for j in col_pairs:
            corners = (_crossing(rows, i, cols, j),
                       _crossing(rows, i, cols, j + 1),
                       _crossing(rows, i + 1, cols, j + 1),
                       _crossing(rows, i + 1, cols, j))
            if any(c is None or not (0 <= c[0] < width and 0 <= c[1] < height)
                   for c in corners):
                continue
            cells.append((i, j, corners))
    if not cells:
        return ()
    top = min(i for i, _, _ in cells)
    left = min(j for _, j, _ in cells)
    return tuple(Cell(row=i - top + 1, col=j - left + 1,
                      corners=tuple((float(x), float(y)) for x, y in c))
                 for i, j, c in cells)


def _about(angle_deg: float) -> np.ndarray:
    return np.arange(angle_deg - MEASURE_DEG, angle_deg + MEASURE_DEG + 1e-9,
                     _FINE_STEP_DEG * 2)


def _as_rows(angle_deg: float) -> float:
    """A direction as the rows' would be: within 45 degrees of across."""
    return (angle_deg + 45.0) % 180.0 - 45.0


def find_grid(frame: np.ndarray, pitch_mm: float = DEFAULT_PITCH_MM,
              corner_deg: float = DEFAULT_CORNER_DEG,
              mm_per_px: float = BENCH_MM_PER_PX) -> Grid:
    """The grid in `frame`, of cuboids about `pitch_mm`, the cells' corner
    `corner_deg`. Raises GridNotFound."""
    if not 30.0 <= corner_deg <= 150.0:
        raise GridNotFound("The corner angle is between 30° and 150°.")
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32)
    height, width = gray.shape
    pitch_px = pitch_mm / mm_per_px

    # The direction of the strongest family, on a small picture first.
    coarse = min(1.0, _COARSE_PX / pitch_px)
    small = cv2.resize(gray, None, fx=coarse, fy=coarse,
                       interpolation=cv2.INTER_AREA)
    small_lines = _lines(small, pitch_px * coarse)
    angle, best = _best_angle(small_lines, pitch_px * coarse,
                              np.arange(0.0, 180.0, _COARSE_STEP_DEG))
    if best < MIN_CONTRAST:
        raise GridNotFound("No grid found.")
    fine = min(1.0, _FINE_SCALE)
    mid = cv2.resize(gray, None, fx=fine, fy=fine,
                     interpolation=cv2.INTER_AREA)
    mid_lines = _lines(mid, pitch_px * fine)
    angle, _ = _best_angle(
        mid_lines, pitch_px * fine,
        np.arange(angle - _FINE_HALF_DEG, angle + _FINE_HALF_DEG + 1e-9,
                  _FINE_STEP_DEG))

    # Which family it is, and the other at the corner angle from it.
    as_rows = _as_rows(angle)
    if abs(as_rows) <= 45.0:
        rows_deg, cols_deg = as_rows, as_rows + corner_deg
    else:
        cols_deg = angle % 180.0
        rows_deg = cols_deg - corner_deg
    rows = _family(mid_lines, rows_deg, rows_deg + 90.0, pitch_px * fine,
                   fine)
    cols = _family(mid_lines, cols_deg, cols_deg - 90.0, pitch_px * fine,
                   fine)
    if rows is None or cols is None:
        raise GridNotFound("No grid found.")

    # What the picture gives for the corner: the weaker family looked for
    # about the setting, the stronger held.
    if abs(as_rows) <= 45.0:
        other, score = _best_angle(mid_lines, pitch_px * fine,
                                   _about(cols_deg))
        measured = other - rows_deg
    else:
        other, score = _best_angle(mid_lines, pitch_px * fine,
                                   _about(rows_deg))
        measured = cols_deg - other
    measured = round(measured, 1) if score >= MIN_CONTRAST else None

    if min(rows.contrast, cols.contrast) < MIN_CONTRAST:
        if measured is not None:
            raise GridNotFound(f"The cuts cross at {measured:.1f}°, not "
                               f"{corner_deg:.1f}°.", measured)
        raise GridNotFound("Cuts found one way only.")
    if len(rows.offsets) < MIN_LINES or len(cols.offsets) < MIN_LINES:
        raise GridNotFound("Too few cuts found.")

    cells = _cells(rows, cols, (width, height))
    return Grid(rows=rows, cols=cols, corner_deg=corner_deg,
                measured_deg=measured, cells=cells, mm_per_px=mm_per_px)

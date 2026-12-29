"""The slice seen whole from above, and where the microscope looks in it
(SLICE_PLAN §6, block 1).

The microscope sees about 6 x 4.6 mm, a slice is up to 1 cm across: the
upper camera, at a saved pose over the microscope, sees the whole dish. Both
stand still, so where the microscope's field lies in that picture is fixed,
measured once (`register`) on a dry slice and kept: a scale, a turn and a
shift. No flip by default: the microscope looks from below, a mirror of the
view from above, and its frames are shown mirrored once more (`rig.Mirrored`),
so the two cancel; `mirrored` is there for a microscope with a mirror inside.

The dish is moved by hand to bring another part of the slice over the
microscope, once the middle of the picture is picked (`PICK_MIDDLE`), so that
the cuboids left round it are seen again after the move. The rim, above the
water, gives the shift roughly (`find_dish`); the microscope's picture before
the move, found in the one after near there (`match_overlap`), gives it to
the micrometer. The shift is all: the tool does not turn, so the dish must
not either; the grid's rows against those before say a turn (`grid_turn`,
`Lattice.turn_of`), only to be told, never made up for. The cuboids are cut at a fixed pitch, so the first grid found sets a
lattice over the whole slice in the first overview (`Lattice`), and a grid
found after a move is named on it (`Lattice.name`): the shift has only to be
right within half a cuboid, the microscope's lines say the rest.

The rim stands higher than the slice and the lens is not telecentric: its
shift in pixels is the slice's times `rim_to_slice` (`DishMove`), measured on
the bench. No Qt and no robot here.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "DISH_DIAMETER_MM",
    "MATCH_BLUR_PX",
    "PICK_MIDDLE",
    "TURNED_DEG",
    "UPPER_AT_SLICE_MM_PER_PX",
    "UPPER_MM_PER_PX",
    "Dish",
    "DishMove",
    "Lattice",
    "Moved",
    "NotFound",
    "Overlap",
    "Registration",
    "box_registration",
    "find_dish",
    "grid_turn",
    "match_overlap",
    "pick_area",
    "register",
    "register_in",
]

# The upper camera's scale at the deck, 2592 x 1944 (DESIGN.md: 26 to 29
# µm/px): the first guess of the microscope's scale in its picture.
UPPER_MM_PER_PX = 0.026
# The upper camera's scale at the slice on the microscope, 2592 x 1944, the
# first guess of the match: the microscope's platform stands far over the
# deck, the camera nearer (the bench, 2026-12-29: a 13 mm disc 870 px across,
# 0.015 to 0.017 mm/px).
UPPER_AT_SLICE_MM_PER_PX = 0.016
# Both pictures blurred alike before they are matched, in upper pixels: the
# upper camera is focused for a plate, the slice far nearer, and its overview
# is soft where the microscope's is sharp (the bench, 2026-12-29: a grid of
# 0.4 mm cuts not seen at all in it). What is matched is the slice's shape.
MATCH_BLUR_PX = 5.0
DISH_DIAMETER_MM = 35.0

# A box drawn by hand about the microscope's field: its size gives the scale
# this far either way, its place where to look (`register_in`).
BOX_SCALE_RANGE = 0.35
MIN_BOX_PX = 16
SCALE_RANGE = 0.15           # the scale looked for this far about the guess:
                             # the slice's height is not known to it
TURN_RANGE_DEG = 10.0        # the turn this far about each quarter turn
MIN_MATCH = 0.4              # normalized correlation of the gradients
MIN_RIM_POINTS = 0.5         # of the rays, finding the rim
UNSURE_CELLS = 0.25          # a cell's middle this far off the lattice's
TURNED_DEG = 0.5             # the dish's rows this far off the first's: said
PICK_MIDDLE = 0.7            # of the microscope's picture each way, picked
                             # before the dish is moved
OVERLAP_SEARCH_MM = 0.3      # the overlap looked for this far about the rim's
MIN_OVERLAP_MATCH = 0.5      # normalized correlation of the gradients
MIN_OVERLAP_PX = 96          # the part still in view, each way, at least

_WORK = 0.5                  # the upper picture's scale for the search
_CROP = 0.7                  # of the microscope's picture matched: turned
                             # 10 degrees it stays inside the frame
_COARSE_TURN_DEG = 2.0
_COARSE_SCALE = 0.04
_FINE_TURN_DEG = 0.25
_FINE_SCALE = 0.005
_FINE_MARGIN_PX = 12


class NotFound(ValueError):
    """What was looked for is not in the picture: the words say what."""


# -- the microscope's field in the upper picture --------------------------------

@dataclass(frozen=True)
class Registration:
    """A microscope pixel p, as shown, is upper pixel A @ (F p, 1): F a flip
    left to right when `mirrored`, then a scale, a turn and a shift."""

    matrix: tuple[tuple[float, float, float], tuple[float, float, float]]
    scale: float
    turn_deg: float
    mirrored: bool
    score: float
    micro_size: tuple[int, int]

    def to_upper(self, points) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 2).copy()
        if self.mirrored:
            p[:, 0] = self.micro_size[0] - 1 - p[:, 0]
        a = np.asarray(self.matrix, float)
        return p @ a[:, :2].T + a[:, 2]

    def linear(self) -> np.ndarray:
        """The 2 x 2 part, the flip included: for directions."""
        a = np.asarray(self.matrix, float)[:, :2]
        if self.mirrored:
            a = a @ np.diag((-1.0, 1.0))
        return a

    def field(self) -> np.ndarray:
        """The microscope's picture's corners in the upper one."""
        w, h = self.micro_size
        return self.to_upper(((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)))


def _gray(frame: np.ndarray) -> np.ndarray:
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame,
                                                      cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def _edges(gray: np.ndarray) -> np.ndarray:
    """The gradient's size, the picture lightly blurred first: lit from
    below or above, a slice's edges are where both cameras agree, whatever
    is darker."""
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _rotation(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array(((math.cos(a), -math.sin(a)), (math.sin(a), math.cos(a))))


def _template(micro: np.ndarray, scale: float, turn_deg: float):
    """The microscope's picture at `scale` (of the upper picture searched),
    turned by `turn_deg` about its middle, its gradient, cut to `_CROP` of
    the picture about the middle. Returns the template and the 2 x 3 map
    from a microscope pixel to the template's."""
    small = cv2.resize(micro, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    # The turned picture in a box that holds it whole.
    r = _rotation(turn_deg)
    corners = np.array(((0, 0), (sw, 0), (sw, sh), (0, sh)), float)
    middle = np.array((sw / 2, sh / 2))
    turned = (corners - middle) @ r.T
    bw = math.ceil(np.ptp(turned[:, 0]))
    bh = math.ceil(np.ptp(turned[:, 1]))
    box_middle = np.array((bw / 2, bh / 2))
    turn = np.hstack((r, (box_middle - r @ middle)[:, None]))
    image = cv2.warpAffine(_edges(small), turn, (bw, bh),
                           flags=cv2.INTER_LINEAR)
    # The middle part, inside the picture whatever the turn within range
    # (the box's own middle; its size the picture's as it is turned).
    tw, th = (sw, sh) if abs(math.sin(math.radians(turn_deg))) < 0.5 \
        else (sh, sw)
    cw, ch = int(tw * _CROP), int(th * _CROP)
    x0, y0 = int(box_middle[0] - cw / 2), int(box_middle[1] - ch / 2)
    template = image[y0:y0 + ch, x0:x0 + cw]
    # Microscope pixel -> small pixel -> turned box -> template.
    to_small = np.array(((scale, 0, 0.5 * scale - 0.5),
                         (0, scale, 0.5 * scale - 0.5)))
    whole = np.vstack((turn, (0, 0, 1))) @ np.vstack((to_small, (0, 0, 1)))
    whole[0, 2] -= x0
    whole[1, 2] -= y0
    return template, whole[:2]


def _match(upper_edges, micro, scale, turn_deg, window=None):
    """The best place of the template in `upper_edges` (or in `window`, x0,
    y0, x1, y1 of it): (score, template's top left to a part of a pixel,
    template map)."""
    template, to_template = _template(micro, scale, turn_deg)
    th, tw = template.shape
    if th < 8 or tw < 8:
        return -1.0, None, None
    x0 = y0 = 0
    area = upper_edges
    if window is not None:
        x0, y0, x1, y1 = (int(v) for v in window)
        x0, y0 = max(0, x0), max(0, y0)
        area = upper_edges[y0:y1 + th, x0:x1 + tw]
    if area.shape[0] < th or area.shape[1] < tw:
        return -1.0, None, None
    result = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (bx, by) = cv2.minMaxLoc(result)
    # The peak to a part of a pixel, each way on a parabola.
    dx = dy = 0.0
    if 0 < bx < result.shape[1] - 1:
        a, b, c = result[by, bx - 1:bx + 2]
        bend = a - 2 * b + c
        dx = 0.5 * (a - c) / bend if bend < 0 else 0.0
    if 0 < by < result.shape[0] - 1:
        a, b, c = result[by - 1:by + 2, bx]
        bend = a - 2 * b + c
        dy = 0.5 * (a - c) / bend if bend < 0 else 0.0
    return float(score), (x0 + bx + dx, y0 + by + dy), to_template


def register(micro_frame: np.ndarray, upper_frame: np.ndarray,
             scale_guess: float, *, mirrored: bool = False,
             quarter_turns=(0, 90, 180, 270),
             scale_range: float = SCALE_RANGE) -> Registration:
    """Where the microscope's picture lies in the upper one, both of the
    same dry slice: scale_guess is the microscope's mm per pixel over the
    upper's. Raises NotFound."""
    micro = _gray(micro_frame)
    if mirrored:
        micro = np.ascontiguousarray(micro[:, ::-1])
    upper = _gray(upper_frame)
    h, w = micro.shape
    # Blurred alike (`MATCH_BLUR_PX`), the microscope's by the scale guessed.
    upper = cv2.GaussianBlur(upper, (0, 0), MATCH_BLUR_PX)
    micro = cv2.GaussianBlur(micro, (0, 0), MATCH_BLUR_PX / scale_guess)

    # Coarse: on the upper picture at half its size, each quarter turn.
    small_upper = cv2.resize(upper, None, fx=_WORK, fy=_WORK,
                             interpolation=cv2.INTER_AREA)
    small_edges = _edges(small_upper)
    best = (-1.0, None)
    scales = scale_guess * np.arange(1 - scale_range, 1 + scale_range + 1e-9,
                                     _COARSE_SCALE)
    for quarter in quarter_turns:
        for turn in np.arange(quarter - TURN_RANGE_DEG,
                              quarter + TURN_RANGE_DEG + 1e-9,
                              _COARSE_TURN_DEG):
            for scale in scales:
                score, at, _ = _match(small_edges, micro, scale * _WORK, turn)
                if score > best[0]:
                    best = (score, (scale, turn, at))
    if best[1] is not None:
        log.info("match, coarse: best %.2f at scale %.4f (guess %.4f), "
                 "turn %.1f", best[0], best[1][0], scale_guess, best[1][1])
    if best[1] is None or best[0] < MIN_MATCH * 0.75:
        raise NotFound("The microscope's picture was not found in the "
                       "overview.")
    scale, turn, at = best[1]

    # Fine: on the whole upper picture, about the coarse answer.
    upper_edges = _edges(upper)
    guess = np.array(at) / _WORK
    best = (-1.0, None)
    for t in np.arange(turn - _COARSE_TURN_DEG, turn + _COARSE_TURN_DEG
                       + 1e-9, _FINE_TURN_DEG):
        for s in np.arange(scale - _COARSE_SCALE * scale_guess,
                           scale + _COARSE_SCALE * scale_guess + 1e-12,
                           _FINE_SCALE * scale_guess):
            window = (guess[0] - _FINE_MARGIN_PX * 3,
                      guess[1] - _FINE_MARGIN_PX * 3,
                      guess[0] + _FINE_MARGIN_PX * 3,
                      guess[1] + _FINE_MARGIN_PX * 3)
            score, place, to_template = _match(upper_edges, micro, s, t,
                                               window)
            if score > best[0]:
                best = (score, (s, t, place, to_template))
    score = best[0]
    if best[1] is not None:
        log.info("match, fine: best %.2f at scale %.4f, turn %.2f, "
                 "mirrored %s", score, best[1][0], best[1][1], mirrored)
    if best[1] is None or score < MIN_MATCH:
        raise NotFound("The microscope's picture was not found in the "
                       "overview.")
    s, t, place, to_template = best[1]
    matrix = to_template.copy()
    matrix[0, 2] += place[0]
    matrix[1, 2] += place[1]
    return Registration(matrix=tuple(map(tuple, matrix.tolist())),
                        scale=float(s), turn_deg=float(t), mirrored=mirrored,
                        score=score, micro_size=(w, h))


def _ordered(box) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in box)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def register_in(micro_frame: np.ndarray, upper_frame: np.ndarray, box, *,
                mirrored: bool = False,
                quarter_turns=(0, 90, 180, 270)) -> Registration:
    """`register` within a box drawn by hand about where the microscope
    looks (x0, y0, x1, y1, upper pixels): the box gives where and about how
    big, the search the rest, in a part of the upper picture twice the box's
    size about it. Raises NotFound."""
    x0, y0, x1, y1 = _ordered(box)
    bw, bh = x1 - x0, y1 - y0
    if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
        raise NotFound("Draw a bigger box.")
    uh, uw = upper_frame.shape[:2]
    cx0, cy0 = max(0, int(x0 - bw / 2)), max(0, int(y0 - bh / 2))
    cx1, cy1 = min(uw, int(x1 + bw / 2)), min(uh, int(y1 + bh / 2))
    part = np.ascontiguousarray(upper_frame[cy0:cy1, cx0:cx1])
    h, w = micro_frame.shape[:2]
    guess = math.sqrt(bw * bh / (w * h))
    try:
        found = register(micro_frame, part, guess, mirrored=mirrored,
                         quarter_turns=quarter_turns,
                         scale_range=BOX_SCALE_RANGE)
    except NotFound as exc:
        raise NotFound("The microscope's picture was not found in the "
                       "box.") from exc
    a = np.asarray(found.matrix, float)
    a[0, 2] += cx0
    a[1, 2] += cy0
    return Registration(matrix=tuple(map(tuple, a.tolist())),
                        scale=found.scale, turn_deg=found.turn_deg,
                        mirrored=found.mirrored, score=found.score,
                        micro_size=found.micro_size)


def box_registration(box, micro_size, *, mirrored: bool = False,
                     turn_deg: float = 0.0) -> Registration:
    """The box drawn by hand as the match itself: its middle the
    microscope's picture's middle, its size the scale, turned `turn_deg`;
    its score 0, nothing having been measured."""
    x0, y0, x1, y1 = _ordered(box)
    w, h = micro_size
    scale = math.sqrt((x1 - x0) * (y1 - y0) / (w * h))
    a = scale * _rotation(turn_deg)
    middle = np.array(((w - 1) / 2, (h - 1) / 2))
    shift = np.array(((x0 + x1) / 2, (y0 + y1) / 2)) - a @ middle
    matrix = np.hstack((a, shift[:, None]))
    return Registration(matrix=tuple(map(tuple, matrix.tolist())),
                        scale=float(scale), turn_deg=float(turn_deg),
                        mirrored=mirrored, score=0.0,
                        micro_size=(int(w), int(h)))


# -- the dish -------------------------------------------------------------------

@dataclass(frozen=True)
class Dish:
    center: tuple[float, float]       # upper pixels
    radius: float


def _circle(points: np.ndarray):
    """The least squares circle through `points` (Kåsa): center, radius."""
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack((x, y, np.ones_like(x)))
    b = x * x + y * y
    (c0, c1, c2), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = c0 / 2, c1 / 2
    return cx, cy, math.sqrt(max(c2 + cx * cx + cy * cy, 0.0))


def find_dish(upper_frame: np.ndarray, radius_px: float,
              tolerance: float = 0.2) -> Dish:
    """The dish's rim in the upper picture: a circle about `radius_px`
    (within `tolerance` of it), found by Hough on a small picture, then
    each of 360 rays from its middle to its outermost strong edge near the
    rim (the wall's outside),
    and a circle fitted to those, the farthest left out twice. Raises
    NotFound."""
    gray = _gray(upper_frame)
    scale = min(1.0, 400.0 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.5).astype(np.uint8)
    low = int(radius_px * (1 - tolerance) * scale)
    high = math.ceil(radius_px * (1 + tolerance) * scale)
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1,
                               minDist=max(small.shape), param1=80,
                               param2=20, minRadius=low, maxRadius=high)
    if circles is None:
        raise NotFound("No dish found.")
    cx, cy, r = (float(v) / scale for v in circles[0][0])

    edges = _edges(gray)
    height, width = gray.shape
    reach = max(6.0, 0.05 * r)
    steps = np.arange(-reach, reach + 0.5, 0.5)
    points = []
    for angle in np.radians(np.arange(0.0, 360.0, 1.0)):
        ux, uy = math.cos(angle), math.sin(angle)
        xs = cx + (r + steps) * ux
        ys = cy + (r + steps) * uy
        inside = (xs >= 1) & (xs < width - 2) & (ys >= 1) & (ys < height - 2)
        if not inside.all():
            continue
        values = cv2.remap(edges, xs.astype(np.float32)[None, :],
                           ys.astype(np.float32)[None, :],
                           cv2.INTER_LINEAR)[0]
        # The outermost strong edge: a rim has two, its wall's inside and
        # outside, and the one taken must be the same all round.
        strong = np.flatnonzero(values >= 0.5 * values.max())
        i = int(strong[-1])
        while i + 1 < len(values) and values[i + 1] > values[i]:
            i += 1
        while i > 0 and values[i - 1] > values[i] and values[i - 1] >=                 0.5 * values.max():
            i -= 1
        if 0 < i < len(values) - 1:
            a, b, c = values[i - 1:i + 2]
            bend = a - 2 * b + c
            i = i + (0.5 * (a - c) / bend if bend < 0 else 0.0)
        d = r + steps[0] + i * 0.5
        points.append((cx + d * ux, cy + d * uy))
    if len(points) < MIN_RIM_POINTS * 360:
        raise NotFound("The dish's rim is not whole in the picture.")
    points = np.array(points)
    for _ in range(2):
        cx, cy, r = _circle(points)
        off = np.abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r)
        keep = off <= max(1.0, 2.5 * float(np.median(off)))
        if keep.sum() < MIN_RIM_POINTS * 360:
            break
        points = points[keep]
    cx, cy, r = _circle(points)
    return Dish(center=(float(cx), float(cy)), radius=float(r))


@dataclass(frozen=True)
class DishMove:
    """The dish from where it was (`before`) to where it is (`after`),
    shifted, never turned: an upper pixel of the slice now to where it was.
    The rim's shift is the slice's times `rim_to_slice`."""

    before: Dish
    after: Dish
    rim_to_slice: float = 1.0

    @property
    def shift(self) -> np.ndarray:
        """The slice's shift in upper pixels, now less before."""
        rim = np.subtract(self.after.center, self.before.center)
        return rim / self.rim_to_slice

    def back(self, points) -> np.ndarray:
        """Upper pixels of the slice now, where those points were before."""
        return np.asarray(points, float).reshape(-1, 2) - self.shift


@dataclass(frozen=True)
class Moved:
    """The slice shifted by `shift` upper pixels since its first overview:
    an upper pixel of the slice now to where it was then."""

    shift: tuple[float, float] = (0.0, 0.0)

    def back(self, points) -> np.ndarray:
        return (np.asarray(points, float).reshape(-1, 2)
                - np.asarray(self.shift, float))


# -- the dish moved: the microscope's pictures before and after ---------------

def pick_area(size) -> tuple[int, int, int, int]:
    """The middle of the microscope's picture picked before a move: left,
    top, right, bottom."""
    w, h = size
    mx, my = w * (1 - PICK_MIDDLE) / 2, h * (1 - PICK_MIDDLE) / 2
    return round(mx), round(my), round(w - mx), round(h - my)


@dataclass(frozen=True)
class Overlap:
    """The slice's shift in microscope pixels, after less before, and how
    well the part still in view matched."""

    shift: tuple[float, float]
    score: float


def match_overlap(before: np.ndarray, after: np.ndarray, guess,
                  search_px: float) -> Overlap:
    """Where the part of `before` still in view lies in `after`, within
    `search_px` of `guess` (the rim's shift, microscope pixels): what is
    left round the picked middle is the same there, the middle emptied."""
    work = 0.5
    small_b = cv2.resize(_gray(before), None, fx=work, fy=work,
                         interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(_gray(after), None, fx=work, fy=work,
                         interpolation=cv2.INTER_AREA)
    eb, ea = _edges(small_b), _edges(small_a)
    h, w = eb.shape
    gx, gy = (float(v) * work for v in guess)
    s = math.ceil(search_px * work)
    # A pixel p of before is p + g in after, give or take s.
    x0, x1 = max(0, math.ceil(-gx)) + s, min(w, math.floor(w - gx)) - s
    y0, y1 = max(0, math.ceil(-gy)) + s, min(h, math.floor(h - gy)) - s
    least = MIN_OVERLAP_PX * work
    if x1 - x0 < least or y1 - y0 < least:
        raise NotFound("Too little of the picture before the move is in "
                       "view.")
    template = eb[y0:y1, x0:x1]
    wx0 = max(0, x0 + math.floor(gx) - s)
    wy0 = max(0, y0 + math.floor(gy) - s)
    wx1 = min(w, x1 + math.ceil(gx) + s)
    wy1 = min(h, y1 + math.ceil(gy) + s)
    window = ea[wy0:wy1, wx0:wx1]
    if (window.shape[0] < template.shape[0]
            or window.shape[1] < template.shape[1]):
        raise NotFound("Too little of the picture before the move is in "
                       "view.")
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(scores)
    if best < MIN_OVERLAP_MATCH:
        raise NotFound("The picture before the move is not in the new one.")
    dx, dy = _peak(scores, bx, by)
    shift = ((wx0 + bx + dx - x0) / work, (wy0 + by + dy - y0) / work)
    return Overlap(shift=(float(shift[0]), float(shift[1])),
                   score=float(best))


def _peak(scores: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """The peak's offset from its pixel: a parabola each way."""
    def one(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else 0.5 * (a - c) / d
    h, w = scores.shape
    dx = one(*scores[y, x - 1:x + 2]) if 0 < x < w - 1 else 0.0
    dy = one(*scores[y - 1:y + 2, x]) if 0 < y < h - 1 else 0.0
    return float(dx), float(dy)


def micro_shift(registration: Registration, upper) -> np.ndarray:
    """An upper picture's shift as the microscope sees it."""
    return np.linalg.solve(registration.linear(), np.asarray(upper, float))


def upper_shift(registration: Registration, micro) -> np.ndarray:
    """A microscope picture's shift in the upper one."""
    return registration.linear() @ np.asarray(micro, float)


def grid_turn(before, now) -> float:
    """How far the cuts turned between two grids of the microscope, its
    rows against theirs: degrees, -90 to 90."""
    turn = now.rows.angle_deg - before.rows.angle_deg
    return (turn + 90.0) % 180.0 - 90.0


# -- the lattice over the whole slice -------------------------------------------

@dataclass(frozen=True)
class Lattice:
    """The cuboids over the whole slice, in the first overview's pixels:
    R0C0's top left corner, and a step along a row (to the next column) and
    down a column (to the next row).

    The names are the slice's own, whatever part the microscope saw first:
    R0C0 is the cell the dish's middle lies in, in the first overview
    (`from_grid`'s `middle`), rows counted down and columns right from it,
    before it 0 or less. A slice of any size is named the same way, and
    `center_mm` puts each cell in millimeters from that middle, along the
    cuts: what the slices before and after are to be laid onto."""

    origin: tuple[float, float]
    col_step: tuple[float, float]
    row_step: tuple[float, float]

    @classmethod
    def from_grid(cls, grid, registration: Registration,
                  move: DishMove | Moved | None = None,
                  middle=None) -> Lattice:
        """Set by a grid (`grid.Grid`) seen by the microscope; R0C0 the
        cell `middle` (the dish's, first overview pixels) lies in, or the
        grid's own first cell without one. Any whole cell gives the
        lattice: the first of the top row there is, R1C1 being often cut by
        the picture's edge when the cuts are turned."""
        if not grid.cells:
            raise NotFound("No whole cuboid in the microscope's picture.")
        first = min(grid.cells, key=lambda c: (c.row, c.col))
        beside = grid.cell(f"R{first.row}C{first.col + 1}")
        under = grid.cell(f"R{first.row + 1}C{first.col}")
        corner = registration.to_upper(first.corners[0])[0]
        across = registration.linear() @ (
            np.subtract(first.corners[1], first.corners[0]))
        down = registration.linear() @ (
            np.subtract(first.corners[3], first.corners[0]))
        # A step is the pitch, the cell's own sides being the lines found.
        if beside is not None:
            across = registration.linear() @ np.subtract(beside.corners[0],
                                                         first.corners[0])
        if under is not None:
            down = registration.linear() @ np.subtract(under.corners[0],
                                                       first.corners[0])
        if move is not None:
            corner = move.back(corner)[0]
        if middle is not None:
            basis = np.column_stack((down, across))
            k = np.floor(np.linalg.solve(basis, np.subtract(middle, corner)))
            corner = corner + k[0] * down + k[1] * across
        return cls(origin=tuple(map(float, corner)),
                   col_step=tuple(map(float, across)),
                   row_step=tuple(map(float, down)))

    @property
    def rows_deg(self) -> float:
        return math.degrees(math.atan2(self.col_step[1], self.col_step[0]))

    def index(self, point) -> tuple[float, float]:
        """Rows and columns from R0C0's top left corner to `point`, first
        overview pixels."""
        basis = np.column_stack((self.row_step, self.col_step))
        i, j = np.linalg.solve(basis, np.subtract(point, self.origin))
        return float(i), float(j)

    def name(self, grid, registration: Registration,
             move: DishMove | Moved | None = None):
        """Each cell of a grid seen now: (cell, its name on the lattice,
        how far its middle is from the lattice's, in cells). Rows and
        columns may be 0 or less: before R0C0's."""
        named = []
        for cell in grid.cells:
            q = registration.to_upper(cell.center)
            if move is not None:
                q = move.back(q)
            i, j = self.index(q[0])
            row, col = round(i - 0.5), round(j - 0.5)
            off = math.hypot(i - 0.5 - row, j - 0.5 - col)
            named.append((cell, f"R{row}C{col}", off))
        return named

    def center_mm(self, name: str, middle, mm_per_px: float
                  ) -> tuple[float, float]:
        """A cell's middle from `middle` (the dish's, first overview
        pixels) in millimeters, along a row and down a column."""
        row, col = (int(v) for v in name[1:].split("C"))
        point = (np.asarray(self.origin) + (row + 0.5) * np.asarray(
            self.row_step) + (col + 0.5) * np.asarray(self.col_step))
        offset = point - np.asarray(middle, float)
        along = np.asarray(self.col_step) / np.linalg.norm(self.col_step)
        down = np.asarray(self.row_step) / np.linalg.norm(self.row_step)
        return (float(offset @ along * mm_per_px),
                float(offset @ down * mm_per_px))

    def turn_of(self, grid, registration: Registration) -> float:
        """How far the dish has turned since the lattice was set: the grid's
        rows now against the lattice's, in the upper picture. Only told:
        the tool does not turn, so a turned dish is turned back by hand."""
        first = grid.cells[0]
        along = registration.linear() @ np.subtract(first.corners[1],
                                                    first.corners[0])
        now = math.degrees(math.atan2(along[1], along[0]))
        return (now - self.rows_deg + 180.0) % 360.0 - 180.0

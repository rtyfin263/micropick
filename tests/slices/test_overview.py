"""The slice seen whole from above (`slices.overview`): where the
microscope's field lies in the upper picture, the dish's rim, and the
cuboids named over the whole slice after the dish is moved. On scenes drawn
in millimeters and seen by both cameras."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from micropick.slices import overview
from micropick.slices.grid import find_grid
from micropick.slices.overview import (
    Dish,
    DishMove,
    Lattice,
    NotFound,
    find_dish,
    register,
)

UPPER = (2592, 1944)
UPPER_MM = 0.026
MICRO = (1600, 1200)
MICRO_MM = 0.00381
DISH_MM = 35.0


class Scene:
    """A dish with a slice on its bottom, in millimeters on the deck: dots
    of tissue, and the chopper's cuts at a fixed pitch."""

    def __init__(self, seed=0, pitch=0.4, cut_deg=3.0, cuts=True):
        rng = np.random.default_rng(seed)
        self.dish_center = np.array((0.0, 0.0))
        self.slice_center = np.array((0.4, -0.3))
        n = 1500
        radius = 4.5 * np.sqrt(rng.uniform(0, 1, n))
        angle = rng.uniform(0, 2 * math.pi, n)
        self.dots = np.column_stack((radius * np.cos(angle),
                                     radius * np.sin(angle) * 0.8))
        self.dot_r = rng.uniform(0.03, 0.18, n)
        self.dot_ink = rng.uniform(-25, 25, n)
        self.pitch = pitch
        self.cut_deg = cut_deg
        self.cuts = cuts

    def moved(self, shift, turn_deg=0.0) -> Scene:
        """The same scene, the dish moved by `shift` mm and turned about
        its middle."""
        other = Scene.__new__(Scene)
        other.__dict__.update(self.__dict__)
        r = overview._rotation(turn_deg)
        pivot = self.dish_center
        other.dish_center = self.dish_center + shift
        other.slice_center = (self.slice_center - pivot) @ r.T + pivot + shift
        other.dots = self.dots
        other.turn = getattr(self, "turn", 0.0) + turn_deg
        return other

    def _slice_to_deck(self, points):
        turn = getattr(self, "turn", 0.0)
        r = overview._rotation(turn)
        return np.asarray(points) @ r.T + self.slice_center

    def draw(self, size, to_pixel, mm_per_px, rim=True):
        """The scene through `to_pixel` (deck mm -> pixel)."""
        width, height = size
        image = np.full((height, width), 140.0, np.float32)
        if rim:
            c = to_pixel(self.dish_center[None, :])[0]
            r = DISH_MM / 2 / mm_per_px
            cv2.circle(image, tuple(np.int32(c * 16)), int(r * 16), 40.0,
                       int(max(2, 0.6 / mm_per_px)), cv2.LINE_AA, shift=4)
        body = np.zeros_like(image)
        mask = np.zeros((height, width), np.uint8)
        outline = self._slice_to_deck(np.column_stack((
            4.7 * np.cos(np.linspace(0, 2 * math.pi, 120)),
            3.8 * np.sin(np.linspace(0, 2 * math.pi, 120)))))
        cv2.fillPoly(mask, [np.int32(to_pixel(outline) * 16)], 255,
                     cv2.LINE_AA, shift=4)
        centers = to_pixel(self._slice_to_deck(self.dots))
        for (u, v), rr, ink in zip(centers, self.dot_r, self.dot_ink):
            rp = rr / mm_per_px
            if -rp < u < width + rp and -rp < v < height + rp:
                cv2.circle(body, (int(u * 16), int(v * 16)),
                           max(1, int(rp * 16)), float(ink), -1,
                           cv2.LINE_AA, shift=4)
        if self.cuts:
            for family in (0.0, 90.0):
                a = math.radians(self.cut_deg + family)
                along = np.array((math.cos(a), math.sin(a)))
                normal = np.array((-along[1], along[0]))
                for k in range(-15, 16):
                    base = normal * (k + 0.37) * self.pitch
                    ends = self._slice_to_deck(np.array(
                        (base - along * 8, base + along * 8)))
                    p = to_pixel(ends)
                    cv2.line(body, tuple(np.int32(p[0] * 16)),
                             tuple(np.int32(p[1] * 16)), -70.0,
                             max(1, int(0.012 / mm_per_px)), cv2.LINE_AA,
                             shift=4)
        image = np.where(mask > 0, image - 30 + body, image)
        image = cv2.GaussianBlur(image, (0, 0), 1.0)
        image += np.random.default_rng(1).normal(0, 3, image.shape)
        return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8),
                            cv2.COLOR_GRAY2BGR)


# The upper camera: its picture's middle 4 mm right of the dish's, turned
# a little; the microscope: its field's middle near the slice's, turned
# 2 degrees, as shown (mirrored twice).
UPPER_MIDDLE = np.array((4.0, 1.0))
UPPER_TURN = 0.7
MICRO_MIDDLE = np.array((1.2, 0.5))
MICRO_TURN = 2.0


def upper_pixel(points):
    r = overview._rotation(-UPPER_TURN)
    p = (np.asarray(points) - UPPER_MIDDLE) @ r.T / UPPER_MM
    return p + np.array(UPPER) / 2


def micro_pixel(points):
    r = overview._rotation(-MICRO_TURN)
    p = (np.asarray(points) - MICRO_MIDDLE) @ r.T / MICRO_MM
    return p + np.array(MICRO) / 2


def _pictures(scene):
    upper = scene.draw(UPPER, upper_pixel, UPPER_MM)
    micro = scene.draw(MICRO, micro_pixel, MICRO_MM, rim=False)
    return upper, micro


@pytest.fixture(scope="module")
def dry():
    return Scene(seed=4)


@pytest.fixture(scope="module")
def registered(dry):
    upper, micro = _pictures(dry)
    return register(micro, upper, MICRO_MM / UPPER_MM)


def test_the_microscope_is_found_in_the_overview(registered):
    found = registered
    assert not found.mirrored
    assert found.scale == pytest.approx(MICRO_MM / UPPER_MM, rel=0.01)
    assert found.turn_deg == pytest.approx(MICRO_TURN - UPPER_TURN, abs=0.3)
    # Each corner of the microscope's field where the scene puts it.
    w, h = MICRO
    corners = np.array(((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)),
                       float)
    r = overview._rotation(MICRO_TURN)
    deck = (corners - np.array(MICRO) / 2) * MICRO_MM @ r.T + MICRO_MIDDLE
    expected = upper_pixel(deck)
    assert np.abs(found.field() - expected).max() < 1.5     # px, 39 µm


def test_a_soft_overview_and_a_scale_guessed_off_still_match(dry):
    """The bench's upper camera is focused for a plate, the slice far nearer:
    its overview is soft, and the scale it is guessed at is off (2026-12-29).
    Both pictures blurred alike, the slice's shape still matches."""
    import cv2

    upper, micro = _pictures(dry)
    soft = cv2.GaussianBlur(upper, (0, 0), 6.0)
    found = register(micro, soft, MICRO_MM / UPPER_MM * 0.88,
                     quarter_turns=(0,))
    assert found.scale == pytest.approx(MICRO_MM / UPPER_MM, rel=0.02)
    middle = found.to_upper([(MICRO[0] / 2, MICRO[1] / 2)])[0]
    assert np.abs(middle - upper_pixel(MICRO_MIDDLE)).max() < 4.0   # px


def _box_about_the_field(grow=1.0, shift=(0.0, 0.0)):
    """A box drawn by hand: about the field, a little off and of another
    size."""
    w, h = MICRO
    r = overview._rotation(MICRO_TURN)
    corners = np.array(((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)),
                       float)
    field = upper_pixel((corners - np.array(MICRO) / 2) * MICRO_MM @ r.T
                        + MICRO_MIDDLE)
    middle = field.mean(axis=0) + np.asarray(shift)
    half = (field.max(axis=0) - field.min(axis=0)) / 2 * grow
    return (*(middle - half), *(middle + half))


def test_a_box_drawn_by_hand_is_refined_by_the_search_in_it(dry):
    """手動粗放，自動細修 (the operator, 2026-12-29): a box 20% too big and
    off by a sixth of the field, the search in it finds the field."""
    upper, micro = _pictures(dry)
    box = _box_about_the_field(grow=1.2, shift=(12.0, -8.0))
    found = overview.register_in(micro, upper, box, quarter_turns=(0,))
    assert found.scale == pytest.approx(MICRO_MM / UPPER_MM, rel=0.02)
    middle = found.to_upper([(MICRO[0] / 2, MICRO[1] / 2)])[0]
    assert np.abs(middle - upper_pixel(MICRO_MIDDLE)).max() < 2.0   # px


def test_a_box_too_small_is_refused(dry):
    upper, micro = _pictures(dry)
    with pytest.raises(NotFound):
        overview.register_in(micro, upper, (10, 10, 15, 15))


def test_the_box_itself_is_a_match_of_its_middle_and_size():
    box = (100.0, 50.0, 260.0, 170.0)
    found = overview.box_registration(box, (1600, 1200))
    assert found.score == 0.0
    assert found.scale == pytest.approx(0.1)
    corners = found.field()
    assert corners.min(axis=0) == pytest.approx((100.0, 50.0), abs=0.2)
    assert corners.max(axis=0) == pytest.approx((260.0, 170.0), abs=0.2)
    mirrored = overview.box_registration(box, (1600, 1200), mirrored=True)
    assert mirrored.field().mean(axis=0) == pytest.approx((180.0, 110.0))


def test_a_mirrored_microscope_is_found_when_said(dry):
    upper, micro = _pictures(dry)
    flipped = np.ascontiguousarray(micro[:, ::-1])
    found = register(flipped, upper, MICRO_MM / UPPER_MM, mirrored=True,
                     quarter_turns=(0,))
    assert found.mirrored
    middle = found.to_upper([(MICRO[0] / 2, MICRO[1] / 2)])[0]
    assert np.abs(middle - upper_pixel(MICRO_MIDDLE)).max() < 1.5


def test_a_picture_of_something_else_is_refused(dry):
    upper, _ = _pictures(dry)
    other, _ = _pictures(Scene(seed=11, cuts=False))
    _, micro_other = _pictures(Scene(seed=11, cuts=False).moved((30.0, 0)))
    with pytest.raises(NotFound):
        register(micro_other, upper, MICRO_MM / UPPER_MM,
                 quarter_turns=(0,))
    assert other.shape == upper.shape


def test_the_dish_rim_is_found(dry):
    upper, _ = _pictures(dry)
    found = find_dish(upper, DISH_MM / 2 / UPPER_MM)
    expected = upper_pixel(dry.dish_center[None, :])[0]
    assert np.abs(np.subtract(found.center, expected)).max() < 0.5
    # The wall's outside: the drawn ring's middle and half its width.
    outside = (DISH_MM / 2 + 0.3) / UPPER_MM
    assert found.radius == pytest.approx(outside, abs=2.0)


def test_no_dish_is_refused():
    blank = np.full((UPPER[1], UPPER[0], 3), 130, np.uint8)
    with pytest.raises(NotFound):
        find_dish(blank, DISH_MM / 2 / UPPER_MM)


def test_a_dish_moved_brings_its_points_back_shifted_only():
    before = Dish(center=(1000.0, 900.0), radius=670.0)
    after = Dish(center=(1080.0, 870.0), radius=670.0)
    move = DishMove(before, after)
    # A slice point 100 px right of the dish's middle, after the move.
    now = np.array(after.center) + (100.0, 0.0)
    assert move.back(now)[0] == pytest.approx((1100.0, 900.0), abs=1e-6)
    # The rim stands higher: its shift is the slice's times rim_to_slice.
    half = DishMove(before, after, rim_to_slice=2.0)
    assert half.back(now)[0] == pytest.approx((1140.0, 885.0), abs=1e-6)


def test_cuboids_are_named_on_the_lattice_after_the_dish_moves(dry,
                                                               registered):
    """The first grid sets the lattice; the dish moved 2.1 mm, the
    microscope's new grid is named on it, as the scene says."""
    _, micro = _pictures(dry)
    first = find_grid(micro, 0.4, 90.0, MICRO_MM)
    upper, _ = _pictures(dry)
    dish_before = find_dish(upper, DISH_MM / 2 / UPPER_MM)
    lattice = Lattice.from_grid(first, registered)
    named = lattice.name(first, registered)
    assert {c.name: n for c, n, _ in named}["R1C1"] == "R0C0"
    assert max(off for _, _, off in named) < 0.1

    moved = dry.moved(np.array((-2.1, 0.8)))
    upper_now, micro_now = _pictures(moved)
    dish_now = find_dish(upper_now, DISH_MM / 2 / UPPER_MM)
    now = find_grid(micro_now, 0.4, 90.0, MICRO_MM)
    assert lattice.turn_of(now, registered) == pytest.approx(0.0, abs=0.15)
    move = DishMove(dish_before, dish_now)
    named = lattice.name(now, registered, move)
    assert max(off for _, _, off in named) < 0.25

    # The truth: each cell's middle now, back on the slice, then on the
    # first picture of the microscope, then on the first grid's numbering.
    to_deck = _inverse(micro_pixel)
    for cell, name, _ in named[:: max(1, len(named) // 15)]:
        deck_now = to_deck(np.array([cell.center]))
        on_slice = (deck_now - moved.dish_center
                    + dry.dish_center)            # where it was, deck mm
        before = micro_pixel(on_slice)[0]
        i, j = _index_in(first, before)
        assert name == f"R{i - 1}C{j - 1}"


def _inverse(to_pixel):
    """Deck mm for a pixel, of a similarity `to_pixel`."""
    probe = np.array(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
    p = to_pixel(probe)
    a = np.column_stack((p[1] - p[0], p[2] - p[0]))
    inverse = np.linalg.inv(a)
    return lambda q: (np.asarray(q) - p[0]) @ inverse.T


def _index_in(grid, pixel):
    """Row and column, from 1, of `pixel` on `grid`'s lines, extended."""
    first = grid.cell("R1C1")
    o = np.array(first.corners[0])
    across = np.subtract(grid.cell("R1C2").corners[0], o)
    down = np.subtract(grid.cell("R2C1").corners[0], o)
    i, j = np.linalg.solve(np.column_stack((down, across)), pixel - o)
    return math.floor(i) + 1, math.floor(j) + 1


def test_a_turned_dish_is_measured_to_be_turned_back(dry, registered):
    """The tool does not turn: a turn of the dish is measured from the
    grid's rows, to be said, never made up for."""
    _, micro = _pictures(dry)
    lattice = Lattice.from_grid(find_grid(micro, 0.4, 90.0, MICRO_MM),
                                registered)
    _, micro_now = _pictures(dry.moved(np.array((0.0, 0.0)), turn_deg=1.0))
    now = find_grid(micro_now, 0.4, 90.0, MICRO_MM)
    assert lattice.turn_of(now, registered) == pytest.approx(1.0, abs=0.15)


def _picked(frame, at):
    """The picked middle emptied: the area's rectangle, at `at` (its left,
    top) in this picture, filled with the dish's gray."""
    x0, y0, x1, y1 = overview.pick_area(MICRO)
    out = frame.copy()
    ax, ay = round(at[0]), round(at[1])
    cv2.rectangle(out, (ax, ay), (ax + x1 - x0, ay + y1 - y0),
                  (150, 150, 150), -1)
    return out


def test_the_picture_before_the_move_is_found_in_the_one_after(dry):
    """The middle picked, the dish moved 2.1 mm: what is left round it is
    found again near the rim's guess, to the micrometer."""
    moved = dry.moved(np.array((-2.1, 0.8)))
    _, before = _pictures(dry)
    _, after = _pictures(moved)
    r = overview._rotation(-MICRO_TURN)
    truth = r @ np.array((-2.1, 0.8)) / MICRO_MM
    x0, y0, _, _ = overview.pick_area(MICRO)
    before = _picked(before, (x0, y0))
    after = _picked(after, (x0 + truth[0], y0 + truth[1]))
    guess = truth + (45.0, -35.0)                # the rim, 0.2 mm off
    search = overview.OVERLAP_SEARCH_MM / MICRO_MM
    found = overview.match_overlap(before, after, guess, search)
    assert found.shift == pytest.approx(tuple(truth), abs=1.5)
    assert found.score > 0.5


def test_a_picture_with_nothing_of_before_in_view_is_refused(dry):
    _, before = _pictures(dry)
    with pytest.raises(NotFound):
        overview.match_overlap(before, before, (1500.0, 0.0), 100.0)
    blank = np.full_like(before, 150)
    with pytest.raises(NotFound):
        overview.match_overlap(before, blank, (-400.0, 100.0), 100.0)


def test_the_picked_area_is_the_middle_seventy_percent_each_way():
    assert overview.pick_area((1600, 1200)) == (240, 180, 1360, 1020)


def test_a_turn_between_two_grids_is_measured(dry):
    _, micro = _pictures(dry)
    _, turned = _pictures(dry.moved(np.array((0.0, 0.0)), turn_deg=-0.8))
    before = find_grid(micro, 0.4, 90.0, MICRO_MM)
    now = find_grid(turned, 0.4, 90.0, MICRO_MM)
    assert overview.grid_turn(before, now) == pytest.approx(-0.8, abs=0.15)


def test_the_dish_middle_is_r0c0_and_each_cell_in_mm_from_it(dry, registered):
    """The slice's own names: R0C0 the cell the dish's middle lies in,
    whatever the microscope saw first; a cell's middle in mm from it."""
    upper, micro = _pictures(dry)
    dish = find_dish(upper, DISH_MM / 2 / UPPER_MM)
    lattice = Lattice.from_grid(find_grid(micro, 0.4, 90.0, MICRO_MM),
                                registered, middle=dish.center)
    i, j = lattice.index(dish.center)
    assert 0.0 <= i < 1.0 and 0.0 <= j < 1.0
    x, y = lattice.center_mm("R0C0", dish.center, UPPER_MM)
    assert abs(x) <= 0.2 + 0.02 and abs(y) <= 0.2 + 0.02
    x2, y2 = lattice.center_mm("R1C3", dish.center, UPPER_MM)
    assert (x2 - x, y2 - y) == pytest.approx((1.2, 0.4), abs=0.02)



def test_the_mock_upper_camera_shows_a_dish_take_first_overview_finds():
    from micropick.slices import mock
    from micropick.slices.overview import UPPER_MM_PER_PX, find_dish

    scene = mock.DishScene(image_size=(2592, 1944))
    frame = scene.render(mock.DISH_CENTER)
    expected = mock.DISH_DIAMETER_MM / 2 / UPPER_MM_PER_PX
    dish = find_dish(frame, expected)
    assert abs(dish.radius - expected) < 0.2 * expected
    assert abs(dish.center[0] - 2592 / 2) < 60
    assert abs(dish.center[1] - 1944 / 2) < 60


def test_a_lattice_is_set_with_r1c1_cut_off_by_the_picture():
    """Cuts turned: the top left cell has a corner out of the picture, so
    the grid has no R1C1; the first whole cell of the top row sets it."""
    from micropick.slices.grid import Cell
    from micropick.slices.overview import Lattice, Registration

    def cell(row, col):
        x, y = 10.0 * col, 10.0 * row
        return Cell(row, col, ((x, y), (x + 10, y), (x + 10, y + 10),
                               (x, y + 10)))

    class Found:
        cells = tuple(cell(r, c) for r in (1, 2, 3) for c in (1, 2, 3)
                      if (r, c) != (1, 1))

        def cell(self, name):
            return next((c for c in self.cells if c.name == name), None)

    same = Registration(matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), scale=1.0,
                        turn_deg=0.0, mirrored=False, score=1.0,
                        micro_size=(100, 100))
    lattice = Lattice.from_grid(Found(), same, middle=(25.0, 25.0))
    assert lattice.col_step == pytest.approx((10.0, 0.0))
    assert lattice.row_step == pytest.approx((0.0, 10.0))
    assert lattice.origin == pytest.approx((20.0, 20.0))

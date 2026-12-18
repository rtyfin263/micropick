"""Which cuboid is picked next (`slices.picking`): nothing on its top or
left, one side touching anywhere in view first, else two round the top left
cuboid, then round the one just picked, top left first; nothing there is a
pause."""

from __future__ import annotations

from micropick.slices.grid import Cell, Family, Grid
from micropick.slices.picking import LEFT_UP, Blades, choose, touching

SIZE = (1600, 1200)
PITCH = 100.0


def square_grid(rows: int, cols: int, x0=0.0, y0=0.0) -> Grid:
    """Cells of `PITCH` pixels, R1C1's top left at (x0, y0)."""
    cells = []
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            x, y = x0 + (c - 1) * PITCH, y0 + (r - 1) * PITCH
            cells.append(Cell(r, c, ((x, y), (x + PITCH, y),
                                     (x + PITCH, y + PITCH), (x, y + PITCH))))
    return Grid(rows=Family(0.0, 90.0, (), PITCH, 1.0),
                cols=Family(90.0, 0.0, (), PITCH, 1.0), corner_deg=90.0,
                measured_deg=90.0, cells=tuple(cells), mm_per_px=0.004)


# A slice over the whole picture, 12 rows of 16 cells: the middle 70% each
# way holds R3..R10, C4..C13 whole. Its names are the grid's own.
GRID = square_grid(12, 16)
NAMES = {cell.name: cell.name for cell in GRID.cells}
# The cells above row 3 and left of column 4 empty: the slice's edge.
EDGE = [f"R{r}C{c}" for r in range(1, 13) for c in range(1, 17)
        if r < 3 or c < 4]


def pick(**kwargs):
    return choose(GRID, NAMES, SIZE, **kwargs)


def test_the_blades_seen_on_the_picture_are_steps_on_the_grid():
    grid = square_grid(3, 3)
    assert Blades.on(grid, (-1.0, 0.02), (0.01, -1.0)) == LEFT_UP
    assert Blades.on(grid, (-1.0, 0.0), (0.0, 1.0)) == Blades((0, -1), (1, 0))
    assert Blades.on(grid, (1.0, 0.0), (1.0, 0.1)) is None    # one way


def test_only_the_blades_sides_may_touch():
    """The blades point left and up: they cut the bottom and the right."""
    there = {(5, 5), (6, 5), (5, 6)}
    assert touching((5, 5), there) == 2              # under and right
    assert touching((5, 5), there | {(4, 5)}) is None    # one above
    assert touching((5, 5), there | {(5, 4)}) is None    # one left
    assert touching((5, 5), {(5, 5), (6, 5)}) == 1


def test_a_full_slice_pauses_with_nothing_to_choose():
    choice = pick()
    assert choice.target is None
    assert choice.why


def test_one_side_touching_anywhere_in_view_goes_first():
    # R7C9's row ends there (the cells right of it gone) and so does the
    # row above it; it touches only the cuboid under it.
    gone = [f"R{r}C{c}" for r in (6, 7) for c in range(10, 17)]
    gone += [f"R6C{c}" for c in range(1, 10)]
    gone += [f"R{r}C{c}" for r in range(1, 6) for c in range(1, 17)]
    gone += [f"R7C{c}" for c in range(1, 9)]
    choice = pick(skipped=gone)
    assert choice.target.name == "R7C9"
    assert choice.target.touching == 1


def test_else_two_sides_round_the_top_left_cuboid():
    choice = pick(skipped=EDGE)
    assert choice.target.name == "R3C4"
    assert choice.target.touching == 2


def test_after_a_pick_the_window_round_it_one_side_first():
    # R3C4 picked: R3C5 touches right and under, R4C4 the same; both two.
    # Then R3C5 picked too: R3C6 two, R4C4 two, R4C5 two... top left first.
    first = pick(picked=["R3C4"], skipped=EDGE, last="R3C4")
    assert first.target.name == "R3C5"              # up before left
    # R4C4 alone in its row's start, R5C4.. gone: it touches only right.
    gone = EDGE + [f"R{r}C4" for r in range(5, 13)]
    one = pick(picked=["R3C4", "R3C5"], skipped=gone, last="R3C5")
    assert one.target.name == "R4C4"
    assert one.target.touching == 1


def test_nothing_free_within_three_cells_of_the_last_pauses():
    # The last pick far on the right; everything round it still full.
    choice = pick(picked=["R3C4"], skipped=EDGE, last="R10C13")
    assert choice.target is None
    assert "R10C13" in choice.why


def test_blades_pointing_left_and_down_start_at_the_bottom_left():
    left_down = Blades(across=(0, -1), up=(1, 0))
    edge = [f"R{r}C{c}" for r in range(1, 13) for c in range(1, 17)
            if r > 10 or c < 4]
    choice = choose(GRID, NAMES, SIZE, skipped=edge, blades=left_down)
    assert choice.target.name == "R10C4"


def test_a_grid_too_small_for_the_middle_offers_nothing():
    grid = square_grid(2, 2, x0=10.0, y0=10.0)
    names = {cell.name: cell.name for cell in grid.cells}
    assert choose(grid, names, SIZE).target is None

"""Which cuboid is picked next (SLICE_PLAN §5, block 2).

Only the cuboids whole inside the middle of the microscope's picture
(`overview.pick_area`) are picked before the dish is moved, so that what is
left round them is seen again after the move.

The tool is an L of two long blades, always mounted pointing left and up as
the picture shows them (`LEFT_UP`): its corner goes on the cuboid's bottom
right corner, the blades along its bottom and right sides. They cut those two
sides only, so a cuboid can be picked only while nothing touches its other
two sides (top and left); what touches it is on the blades' sides
(`touching`, 0 to 2). The next one (`choose`):

1. any in view with one side touching (or none), top left first;
2. else, round the top left cuboid in view, a window of 7 x 7 cells
   (`WINDOW`, empty cells and all), one with both blade sides touching, top
   left first;
3. after a pick, the same window round the cuboid picked: one side before
   two, top left first;
4. nothing there: no choice, picking pauses for the operator.

A cuboid is any cell of the grid found, by its slice name, not picked and not
skipped. No Qt here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Cell, Grid
from .overview import pick_area

__all__ = ["LEFT_UP", "WINDOW", "Blades", "Choice", "Ranked", "choose",
           "in_area", "row_col", "touching"]

WINDOW = 3          # cells each way from the middle: a window of 7 x 7


def row_col(name: str) -> tuple[int, int]:
    """"R3C-1" -> (3, -1)."""
    row, col = name[1:].split("C")
    return int(row), int(col)


def in_area(cell: Cell, size) -> bool:
    """The whole cell inside the picked middle of a picture of `size`."""
    x0, y0, x1, y1 = pick_area(size)
    return all(x0 <= u <= x1 and y0 <= v <= y1 for u, v in cell.corners)


@dataclass(frozen=True)
class Blades:
    """Each blade's way from the L's corner, as a step on the grid:
    (rows, columns), e.g. (0, -1) for a blade pointing left."""

    across: tuple[int, int]
    up: tuple[int, int]

    @classmethod
    def on(cls, grid: Grid, across_px, up_px) -> Blades | None:
        """The blades seen on the picture (`blade_across_px`,
        `blade_up_px`) as steps on `grid`: each the grid's way nearest it.
        None when the two come out the same way."""
        first = grid.cells[0]
        right = np.subtract(first.corners[1], first.corners[0])
        down = np.subtract(first.corners[3], first.corners[0])
        right, down = right / np.linalg.norm(right), down / np.linalg.norm(down)

        def step(direction) -> tuple[int, int]:
            d = np.asarray(direction, float)
            along_col, along_row = float(d @ right), float(d @ down)
            if abs(along_col) >= abs(along_row):
                return (0, 1 if along_col > 0 else -1)
            return (1 if along_row > 0 else -1, 0)

        across, up = step(across_px), step(up_px)
        if across[0] == up[0] or across[1] == up[1]:
            return None
        return cls(across, up)


# How the L is always mounted: from its corner one blade left, one up.
LEFT_UP = Blades(across=(0, -1), up=(-1, 0))


@dataclass(frozen=True)
class Ranked:
    cell: Cell
    name: str
    touching: int        # sides touching a cuboid: the blades' sides only


@dataclass(frozen=True)
class Choice:
    """The cuboid next, or None and why: picking pauses."""

    target: Ranked | None
    why: str = ""


def _plus(rc, step, k=1) -> tuple[int, int]:
    return rc[0] + k * step[0], rc[1] + k * step[1]


def touching(rc, there, blades: Blades = LEFT_UP) -> int | None:
    """Sides of the cuboid at `rc` touching another in `there`: None while
    one touches a side the blades point toward."""
    a, u = blades.across, blades.up
    if _plus(rc, a) in there or _plus(rc, u) in there:
        return None
    return (_plus(rc, a, -1) in there) + (_plus(rc, u, -1) in there)


def _top_left(rc, blades: Blades) -> tuple[int, int]:
    """Smaller first the farther the way the blades point (top left for
    blades pointing left and up): along both, then up first."""
    a, u = blades.across, blades.up
    along_u = rc[0] * u[0] + rc[1] * u[1]
    along_a = rc[0] * a[0] + rc[1] * a[1]
    return (-(along_u + along_a), -along_u)


def choose(grid: Grid, names: dict[str, str], size, *, picked=(),
           skipped=(), last: str | None = None,
           blades: Blades = LEFT_UP) -> Choice:
    """The cuboid picked next by the module's rules; `last` the one
    picked just before, if any, round which the window is."""
    gone = set(picked) | set(skipped)
    there = {row_col(names[cell.name]) for cell in grid.cells
             if cell.name in names and names[cell.name] not in gone}
    found = []
    for cell in grid.cells:
        name = names.get(cell.name)
        if name is None or name in gone or not in_area(cell, size):
            continue
        sides = touching(row_col(name), there, blades)
        if sides is not None:
            found.append(Ranked(cell, name, sides))
    if not found:
        return Choice(None, "No cuboid free on its top and left.")

    def best(items):
        return min(items, key=lambda r: _top_left(row_col(r.name), blades))

    def window(middle):
        return [r for r in found
                if abs(row_col(r.name)[0] - middle[0]) <= WINDOW
                and abs(row_col(r.name)[1] - middle[1]) <= WINDOW]

    if last is not None:
        near = window(row_col(last))
        if not near:
            return Choice(None, f"None free within 3 cells of {last}.")
        least = min(r.touching for r in near)
        return Choice(best([r for r in near if r.touching == least]))
    one = [r for r in found if r.touching <= 1]
    if one:
        return Choice(best(one))
    corner = min((rc for rc in there),
                 key=lambda rc: _top_left(rc, blades))
    two = [r for r in window(corner) if r.touching == 2]
    if not two:
        return Choice(None, "None free within 3 cells of the top left "
                      "cuboid.")
    return Choice(best(two))

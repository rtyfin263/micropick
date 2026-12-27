"""Cutting a cuboid free (SLICE_PLAN §9, the picking actions, step 4). No
Qt and no robot: the moves, which `Rig.cut` makes.

The L's corner stands on the cuboid's bottom right (`picking.LEFT_UP`), its
blades along the cuts there. From the slice's top (the membrane and the
slice's thickness) the tool goes down `layer_mm` at a time; at each layer it
works into the cut with a cross of small moves - left, back, right, back,
up, back, down, back, `wiggle_mm` each - since the blades never lie quite in
the chopper's cuts, and pressed straight down they would push a neighbor
out. The last layer is `press_mm` under the membrane: pressing on it a
little is accepted, the bits it leaves are washed off in the washing plate.
Then the tool rises `lift_mm`, still beside the cuboid, to drag it out.

Z never goes up and down at a layer: that pulls the tissue or the membrane
up. The wiggle is in the robot's X and Y, the same both ways, so the
picture's mirror does not change it.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Move", "Settings", "layers", "plan"]

# A layer's last height this near the bottom is the bottom.
TOL_MM = 1e-4


@dataclass(frozen=True)
class Settings:
    thickness_mm: float = 0.4
    layer_mm: float = 0.05
    wiggle_mm: float = 0.02
    press_mm: float = 0.02
    speed_mm_s: float = 0.5
    lift_mm: float = 0.2


@dataclass(frozen=True)
class Move:
    """One straight move of the tool, at `speed` mm/s."""

    x: float
    y: float
    z: float
    speed: float


def layers(top: float, bottom: float, step: float) -> list[float]:
    """The heights from under `top` down to `bottom`, `step` apart, the
    last `bottom` itself."""
    if step <= 0:
        raise ValueError("a layer has to be thicker than 0")
    zs: list[float] = []
    z = float(top)
    while z - step > bottom + TOL_MM:
        z -= step
        zs.append(round(z, 4))
    zs.append(float(bottom))
    return zs


def plan(xy, membrane_z: float, settings: Settings = Settings()) -> list[Move]:
    """The moves from the slice's top over `xy` (the tool already there)
    down through the layers, each worked in with the cross, to the press
    under `membrane_z`, then up `lift_mm`."""
    x, y = float(xy[0]), float(xy[1])
    top = float(membrane_z) + settings.thickness_mm
    bottom = float(membrane_z) - settings.press_mm
    w, speed = settings.wiggle_mm, settings.speed_mm_s
    moves: list[Move] = []
    for z in layers(top, bottom, settings.layer_mm):
        moves.append(Move(x, y, z, speed))
        if w > 0:
            for dx, dy in ((-w, 0.0), (w, 0.0), (0.0, -w), (0.0, w)):
                moves.append(Move(x + dx, y + dy, z, speed))
                moves.append(Move(x, y, z, speed))
    moves.append(Move(x, y, bottom + settings.lift_mm, speed))
    return moves

"""Every move down slows as it nears its end (SLICE_PLAN §9, the picking
actions): the tool over a slice, the washing plate or a well, a step of
Find focus, is a long blade on a small robot, and a fast stop at the end of
a long way down is where it would hit. No Qt and no robot here: the heights
and speeds of the way down, which `Rig` moves through.

Farther than `FAR_MM` over the end the robot's own speed; from there
`FAR_SPEED_MM_S`; the last `NEAR_MM` at `NEAR_SPEED_MM_S`. A way up is one
move: nothing is hit going up.
"""

from __future__ import annotations

__all__ = ["FAR_MM", "FAR_SPEED_MM_S", "NEAR_MM", "NEAR_SPEED_MM_S",
           "segments"]

FAR_MM = 5.0
FAR_SPEED_MM_S = 5.0
NEAR_MM = 1.0
NEAR_SPEED_MM_S = 1.0
# Closer than this is no move.
TOL_MM = 1e-4


def segments(z_from: float, z_to: float) -> list[tuple[float, float | None]]:
    """The way from `z_from` to `z_to` as (height, speed) moves, a speed of
    None the robot's own: down, at most three, slower the nearer the end;
    up, one; none if there is no way."""
    z_from, z_to = float(z_from), float(z_to)
    if abs(z_from - z_to) < TOL_MM:
        return []
    if z_to > z_from:
        return [(z_to, None)]
    moves: list[tuple[float, float | None]] = []
    for over, speed in ((FAR_MM, None), (NEAR_MM, FAR_SPEED_MM_S)):
        if z_from - z_to > over + TOL_MM:
            moves.append((z_to + over, speed))
            z_from = z_to + over
    moves.append((z_to, NEAR_SPEED_MM_S))
    return moves

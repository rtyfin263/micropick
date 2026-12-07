"""What an automatic measurement may do by itself (SLICE_PLAN §9, step 3).

Find focus, Calibrate and what measures the tool start only with the thing
measured in the middle of the picture, where the lens is truest, and move
the tool no further than `MAX_MOVE_MM` from where it stood, across or down:
past that it stops and asks for the tool to be brought near the focus by
hand (`NeedsHand`), which the window says in a box, not a toast. Up is not
limited: up is away from everything. No Qt and no robot here.
"""

from __future__ import annotations

import math

from .calibration import CalibrationRefused

__all__ = ["MAX_MOVE_MM", "MIDDLE_FRACTION", "NeedsHand", "off_middle",
           "too_far"]

# The middle: this fraction of the picture's width and of its height either
# side of its center (the middle half each way).
MIDDLE_FRACTION = 0.25
MAX_MOVE_MM = 3.0


class NeedsHand(CalibrationRefused):
    """Stopped: the operator is to move the tool by hand first."""


def off_middle(point, size, what: str = "blade") -> str:
    """Why `point` is not in the middle of a picture of `size`, or ""."""
    width, height = size
    if (abs(point[0] - width / 2) > MIDDLE_FRACTION * width
            or abs(point[1] - height / 2) > MIDDLE_FRACTION * height):
        return (f"Move the {what} to the middle of the picture by hand "
                f"first.")
    return ""


def too_far(start, target) -> str:
    """Why the move from `start` to `target` (x, y, z) is more than an
    automatic one may make, or ""."""
    across = math.hypot(target[0] - start[0], target[1] - start[1])
    down = start[2] - target[2]
    if across > MAX_MOVE_MM or down > MAX_MOVE_MM:
        return (f"That would move the tool {max(across, down):.1f} mm, more "
                f"than {MAX_MOVE_MM:g} mm: bring it near the focus by hand "
                f"first.")
    return ""

"""The washing plate (SLICE_PLAN §9, steps 9 to 11): the cuboid picked up is
let out over the lower camera's middle, taken in again and let out once
more, rinsing off what the cut left on it; then the lower camera counts the
cuboids there. One is to be picked up again; none (stuck on the blade or
lost) or more than one is for the operator, the tool left over the middle.

The counting is the main program's cuboid model (`core.vision.cuboids`),
boxes only, none of its shape windows: those are the upper camera's. A box
counts as a cuboid while its sides are between `SIZE_SPAN` of the cuboid's
size through the lower camera's map; with no map every box counts. The
model was trained on the upper camera's pictures: whether it sees cuboids
through the plate's bottom is a bench check. In --mock, and with no model
file, the stand-in (`core.vision.standin`) says so in the count.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .. import paths
from ..config.schema import PickingConfig
from ..core.vision import cuboids
from ..core.vision.standin import StandInDetector

__all__ = ["SIZE_SPAN", "Count", "Counter", "model_path"]

log = logging.getLogger(__name__)

SIZE_SPAN = (0.5, 2.0)


@dataclass(frozen=True)
class Count:
    """The boxes the model found (x0, y0, x1, y1 in pixels), those of a
    cuboid's size, and whether it was the stand-in."""
    boxes: tuple
    cuboids: tuple
    standin: bool

    @property
    def n(self) -> int:
        return len(self.cuboids)

    def said(self) -> str:
        words = (f"{self.n} cuboid{'' if self.n == 1 else 's'} in the "
                 f"washing plate.")
        return f"{words} (Stand-in detector.)" if self.standin else words


def model_path(name: str):
    """The model's file: `name` in `ml_models/`, else the first `.pt` there;
    None for none."""
    folder = paths.ml_models_dir()
    if name:
        path = folder / name
        return path if path.is_file() else None
    found = sorted(folder.glob("*.pt")) if folder.is_dir() else []
    return found[0] if found else None


def of_size(boxes, mm_per_px: float | None, cuboid_mm: float) -> tuple:
    """The boxes whose two sides are within `SIZE_SPAN` of a cuboid's."""
    if mm_per_px is None:
        return tuple(boxes)
    low, high = (cuboid_mm * f / mm_per_px for f in SIZE_SPAN)
    return tuple(box for box in boxes
                 if all(low <= side <= high
                        for side in (box[2] - box[0], box[3] - box[1])))


class Counter:
    """The model, loaded at the first count (seconds: on a worker)."""

    def __init__(self, *, mock: bool = False):
        self.mock = mock
        self._model = None
        self._name = None
        self.standin = False

    def _load(self, name: str) -> None:
        if self._model is not None and self._name == name:
            return
        path = None if self.mock else model_path(name)
        if path is None:
            log.warning("no cuboid model%s: the stand-in counts",
                        f" {name}" if name else "")
            self._model, self.standin = StandInDetector(), True
        else:
            from ..core.vision.yolo import load_detector
            self._model, self.standin = load_detector(path).model, False
        self._name = name

    def count(self, frame: np.ndarray, *, name: str = "",
              mm_per_px: float | None = None,
              cuboid_mm: float = 0.4) -> Count:
        """Blocking: the model on `frame`."""
        self._load(name)
        boxes, _confs = cuboids.detect_boxes(self._model, frame,
                                             PickingConfig())
        boxes = tuple(tuple(float(v) for v in box) for box in boxes)
        return Count(boxes, of_size(boxes, mm_per_px, cuboid_mm),
                     self.standin)

"""The grid a slice was chopped into (`slices.grid`), on pictures drawn as
the microscope shows one: a slice on the membrane, cut by hand."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from micropick.slices import grid
from micropick.slices.grid import GridNotFound, find_grid

SIZE = (1600, 1200)
MM_PER_PX = grid.BENCH_MM_PER_PX


def chopped(pitch_mm=0.4, rows_deg=2.0, corner_deg=90.0, *, dark=True,
            wander=0.05, seed=0, slice_fraction=0.8):
    """A slice cut into cuboids: lines across at `rows_deg`, lines down at
    `corner_deg` from them, each line off its place by up to `wander` of a
    pitch, as a hand leaves them. Returns the picture and each family's
    offsets (as `grid.Family` has them)."""
    rng = np.random.default_rng(seed)
    width, height = SIZE
    pitch = pitch_mm / MM_PER_PX
    frame = np.full((height, width), 150.0, np.float32)
    # The slice: a darker, textured patch over most of the picture.
    tissue = np.zeros((height, width), np.uint8)
    cv2.ellipse(tissue, (width // 2, height // 2),
                (int(width * slice_fraction / 1.6),
                 int(height * slice_fraction / 1.6)), 0, 0, 360, 255, -1)
    texture = cv2.GaussianBlur(rng.normal(0, 25, (height, width))
                               .astype(np.float32), (0, 0), 6)
    frame = np.where(tissue > 0, 110 + texture, frame)
    cut = np.zeros((height, width), np.uint8)
    truth = []
    for angle, normal in ((rows_deg, rows_deg + 90.0),
                          (rows_deg + corner_deg,
                           rows_deg + corner_deg - 90.0)):
        n = np.array((math.cos(math.radians(normal)),
                      math.sin(math.radians(normal))))
        along = np.array((-n[1], n[0]))
        middle = np.array((width / 2, height / 2)) @ n
        offsets = []
        k = -40
        while k <= 40:
            t = middle + (k + 0.3) * pitch + rng.uniform(-wander, wander) * pitch
            k += 1
            base = n * t
            ends = [base - along * 4000, base + along * 4000]
            cv2.line(cut, tuple(np.int32(ends[0] * 16)),
                     tuple(np.int32(ends[1] * 16)), 255, 4, cv2.LINE_AA,
                     shift=4)
            offsets.append(t)
        truth.append(offsets)
    cut = np.where(tissue > 0, cut, 0).astype(np.float32) / 255.0
    frame = frame + (-70.0 if dark else 70.0) * cut
    frame = cv2.GaussianBlur(frame, (0, 0), 1.2)
    frame += rng.normal(0, 4, frame.shape)
    gray = np.clip(frame, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), truth


def _near(found, truth, tol):
    """Each offset found has one of the truth's within `tol`."""
    truth = np.array(truth)
    return all(np.min(np.abs(truth - f)) <= tol for f in found)


def test_a_square_grid_of_0_4_mm_is_found():
    frame, (rows, cols) = chopped(rows_deg=2.0)
    found = find_grid(frame, 0.4, 90.0, MM_PER_PX)
    assert found.rows.angle_deg == pytest.approx(2.0, abs=0.3)
    assert found.cols.angle_deg == pytest.approx(92.0, abs=0.3)
    assert found.pitch_mm == pytest.approx((0.4, 0.4), abs=0.02)
    assert _near(found.rows.offsets, rows, 3.0)
    assert _near(found.cols.offsets, cols, 3.0)
    assert found.measured_deg == pytest.approx(90.0, abs=0.5)
    n_rows, n_cols = found.shape
    assert n_rows >= 6 and n_cols >= 9
    assert len(found.cells) >= 40


def test_cells_are_numbered_from_the_top_left():
    frame, _ = chopped(rows_deg=-3.0)
    found = find_grid(frame, 0.4, 90.0, MM_PER_PX)
    first, = [c for c in found.cells if c.name == "R1C1"]
    beside = found.cell("R1C2")
    under = found.cell("R2C1")
    assert beside.center[0] > first.center[0] + 80
    assert under.center[1] > first.center[1] + 80
    # A cell is a pitch across.
    x0, y0 = first.corners[0]
    x1, y1 = first.corners[1]
    assert math.hypot(x1 - x0, y1 - y0) * MM_PER_PX == pytest.approx(
        0.4, abs=0.04)


def test_0_25_mm_and_bright_cuts():
    frame, (rows, cols) = chopped(pitch_mm=0.25, rows_deg=10.0, dark=False,
                                  seed=3)
    found = find_grid(frame, 0.25, 90.0, MM_PER_PX)
    assert found.rows.angle_deg == pytest.approx(10.0, abs=0.3)
    assert found.pitch_mm == pytest.approx((0.25, 0.25), abs=0.015)
    assert _near(found.rows.offsets, rows, 3.0)
    assert _near(found.cols.offsets, cols, 3.0)


def test_a_grid_cut_off_square_is_said_and_fits_when_typed():
    frame, (rows, cols) = chopped(rows_deg=1.0, corner_deg=86.0, seed=5)
    with pytest.raises(GridNotFound) as square:
        find_grid(frame, 0.4, 90.0, MM_PER_PX)
    assert square.value.measured_deg == pytest.approx(86.0, abs=0.5)
    assert "86" in str(square.value)
    typed = find_grid(frame, 0.4, square.value.measured_deg, MM_PER_PX)
    assert typed.cols.angle_deg == pytest.approx(87.0, abs=0.4)
    assert _near(typed.rows.offsets, rows, 3.0)
    assert _near(typed.cols.offsets, cols, 3.0)


def test_a_corner_a_little_off_is_said_beside_the_grid():
    frame, _ = chopped(rows_deg=1.0, corner_deg=89.6, seed=6)
    found = find_grid(frame, 0.4, 90.0, MM_PER_PX)
    assert found.measured_deg == pytest.approx(89.6, abs=0.3)


def test_lines_down_the_stronger_still_give_rows_across():
    """A grid turned near 45 degrees, or the columns' cuts the deeper: the
    rows are still the lines within 45 degrees of across."""
    frame, _ = chopped(rows_deg=30.0, corner_deg=88.0, seed=7)
    found = find_grid(frame, 0.4, 88.0, MM_PER_PX)
    assert found.rows.angle_deg == pytest.approx(30.0, abs=0.4)
    assert found.cols.angle_deg == pytest.approx(118.0, abs=0.4)


def test_no_grid_is_refused():
    rng = np.random.default_rng(1)
    blank = cv2.GaussianBlur(rng.normal(130, 20, (1200, 1600))
                             .astype(np.float32), (0, 0), 6)
    frame = np.clip(blank, 0, 255).astype(np.uint8)
    with pytest.raises(GridNotFound):
        find_grid(frame, 0.4, 90.0, MM_PER_PX)


def test_cuts_one_way_only_are_refused():
    width, height = SIZE
    one_way = np.full((height, width), 120, np.uint8)
    pitch = 0.4 / MM_PER_PX
    for k in range(int(height / pitch) + 1):
        y = int(k * pitch + 20)
        cv2.line(one_way, (0, y), (width, y + 30), 40, 4, cv2.LINE_AA)
    with pytest.raises(GridNotFound) as refused:
        find_grid(one_way, 0.4, 90.0, MM_PER_PX)
    assert refused.value.measured_deg is None


def test_a_corner_angle_out_of_reason_is_refused():
    frame, _ = chopped()
    with pytest.raises(GridNotFound):
        find_grid(frame, 0.4, 170.0, MM_PER_PX)

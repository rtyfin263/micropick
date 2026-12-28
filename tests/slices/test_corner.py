"""The L tool's corner, found on photos taken under the bench microscope
(1600x1200, as the slices program saves them; JPEG here, within 0.2 px of
the PNGs). Where the corner is was read off each photo."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from micropick.slices.corner import MIN_ANGLE_DEG, corner_refusal, find_corner

DATA = Path(__file__).with_name("data")


def photo(name):
    frame = cv2.imread(str(DATA / f"{name}.jpg"))
    assert frame is not None, name
    return frame


@pytest.mark.parametrize("name, where", [
    ("corner_center", (942, 665)),
    ("corner_edge_of_picture", (316, 1098)),
    ("corner_dim_light", (840, 616)),
    ("corner_remounted", (801, 636)),
])
def test_the_corner_is_found(name, where):
    corner = find_corner(photo(name))
    assert corner is not None
    assert np.hypot(*np.subtract(corner.point, where)) < 3
    assert corner.angle_deg > MIN_ANGLE_DEG


def test_a_remounted_tool_shows_its_turn():
    before = find_corner(photo("corner_center"))
    after = find_corner(photo("corner_remounted"))
    assert abs(before.tilt_deg) < 1.5
    assert after.tilt_deg - before.tilt_deg > 2


@pytest.mark.parametrize("name", ["no_blade", "dark"])
def test_no_blade_no_corner(name):
    """The light's window has its own blurred L: that is no corner."""
    assert find_corner(photo(name)) is None


def test_mirrored_the_corner_mirrors():
    frame = photo("corner_center")
    corner = find_corner(frame)
    mirrored = find_corner(cv2.flip(frame, 1))
    assert mirrored is not None
    width = frame.shape[1]
    assert np.hypot(mirrored.point[0] - (width - 1 - corner.point[0]),
                    mirrored.point[1] - corner.point[1]) < 1


def test_gray_and_blank_frames():
    gray = cv2.cvtColor(photo("corner_center"), cv2.COLOR_BGR2GRAY)
    assert find_corner(gray) is not None
    assert find_corner(np.zeros((1200, 1600), np.uint8)) is None


def test_a_frame_with_no_blade_says_why():
    blank = np.full((1200, 1600), 128, np.uint8)
    assert corner_refusal(blank) == "no up and across edge"

"""`--mock`: the blade as a microscope would see it, on the mock robot.

The blade is an L, as the bench photos show it: a plate up and to the left
of its corner on the mirrored picture, its edges sharp, turned a little, in
the light's window. The robot's pose puts the corner on a pixel through the
notebook's last map, so what a calibration measures can be compared with
what was put in. A frame is drawn unmirrored: `rig.Mirrored` turns it, as
the real one.
The upper camera is the main program's marker scene, which follows the
gantry; the lower one a plain numbered picture.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..hardware.camera import BackgroundCamera
from ..hardware.mock import (FakeVideoCapture, MarkerScene, MockRobot,
                             open_scene_camera)
from .calibration import PixelToRobot
from .rig import RESOLUTION, Mirrored

__all__ = ["DEVICE", "DEVICES", "TRUE_MAP", "l_corner", "mock_robot",
           "open_mock_camera", "open_mock_microscope"]

DEVICE = "Mock microscope"
# role -> the mock device that is that camera at the start.
DEVICES = {"microscope": DEVICE, "upper": "Mock upper camera",
           "lower": "Mock lower camera"}
# Of mirrored frames, as every map here.
TRUE_MAP = PixelToRobot(((0.0038953175, -0.0000685829, 291.0435928),
                         (-0.0001803626, -0.0038690407, 135.2691247)))
START = (294.0, 133.2, 99.5)
# Where the mock blade is sharp: the start's height. Off it, the picture
# blurs, so a focus finds this.
FOCUS_Z = START[2]
# Mild, as the bench photos: the blade is still found 0.5 mm off.
BLUR_PX_PER_MM = 3.0
TOP_MM = 160.0


def mock_robot() -> MockRobot:
    return MockRobot(position=START, noise_mm=0.001, top_mm=TOP_MM)


# The L as drawn: the across edge turned this far, the up edge this far
# from square to it (the bench photos: 0.3 to 0.8 and 86 to 87 degrees).
TILT_DEG = 0.6
ANGLE_DEG = 86.5
_SUBPIXEL = 4                          # cv2's fractional bits for drawing


def l_corner(frame_size, point, tilt_deg: float = TILT_DEG,
             angle_deg: float = ANGLE_DEG) -> np.ndarray:
    """A mirrored frame of the L with its corner (where its edges' lines
    cross) at `point`."""
    frame_w, frame_h = frame_size
    frame = np.empty((frame_h, frame_w, 3), np.uint8)
    corner = np.asarray(point, dtype=float)
    across = np.radians(tilt_deg)
    up = across + np.radians(angle_deg)
    along = np.array((np.cos(across), np.sin(across)))       # to the right
    rise = -np.array((np.cos(up), np.sin(up)))               # upward
    far = 4000.0
    # The light's window, blurred as out of focus (drawn small, for speed),
    # then the plate, sharp.
    small = np.full((frame_h // 8, frame_w // 8, 3), 12, np.uint8)
    _fill(small, [(corner + along * 140 + rise * far) / 8,
                  (corner + along * 140 - rise * 150) / 8,
                  (corner - along * far - rise * 150) / 8,
                  (corner - along * far + rise * far) / 8], (235, 240, 240))
    small = cv2.GaussianBlur(small, (0, 0), 3)
    frame[:] = cv2.resize(small, (frame_w, frame_h),
                          interpolation=cv2.INTER_LINEAR)
    _fill(frame, [corner + rise * far, corner, corner - along * far,
                  corner - along * far + rise * far], (150, 170, 175))
    # The printed plate's grain, which a focus scores: fixed in the frame.
    return cv2.add(frame, _grain(frame.shape))


_GRAIN: dict = {}


def _grain(shape) -> np.ndarray:
    if shape not in _GRAIN:
        rng = np.random.default_rng(1)
        _GRAIN[shape] = rng.integers(0, 12, shape, dtype=np.uint8)
    return _GRAIN[shape]


def _fill(frame, polygon, color) -> None:
    points = np.rint(np.array(polygon) * (1 << _SUBPIXEL)).astype(np.int32)
    cv2.fillPoly(frame, [points], color, cv2.LINE_AA, _SUBPIXEL)


def _out_of_focus(frame: np.ndarray, off_mm: float) -> np.ndarray:
    """`frame` blurred as `off_mm` from the focus would blur it."""
    sigma = BLUR_PX_PER_MM * off_mm
    if sigma < 0.1:
        return frame
    return cv2.GaussianBlur(frame, (0, 0), sigma)


def _render(robot: MockRobot):
    def render(_index: int) -> np.ndarray:
        pose = robot.get_position(verbose=False)[0]
        frame = l_corner(RESOLUTION, TRUE_MAP.pixel(pose["x"], pose["y"]))
        frame = _out_of_focus(frame, abs(pose["z"] - FOCUS_Z))
        return np.ascontiguousarray(frame[:, ::-1])

    return render


def open_mock_microscope(robot: MockRobot) -> Mirrored:
    capture = FakeVideoCapture(*RESOLUTION, fps=20.0, render=_render(robot))
    return Mirrored(BackgroundCamera(capture, label="microscope",
                                     resolution=RESOLUTION, warmup=1))


def open_mock_camera(role: str, device_name: str, robot: MockRobot):
    """What the mock `device_name` shows, opened as `role`'s camera: each
    mock device is the camera it is named for, whichever role it is given."""
    from .cameras import LABELS, MODES
    if device_name == DEVICES["microscope"]:
        return open_mock_microscope(robot)
    label = LABELS[role]
    if device_name == DEVICES["upper"]:
        return open_scene_camera(robot, MarkerScene(image_size=MODES["upper"]),
                                 label=label)
    capture = FakeVideoCapture(*MODES["lower"], fps=5.0)
    return BackgroundCamera(capture, label=label, resolution=MODES["lower"],
                            warmup=1)

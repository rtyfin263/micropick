"""`--mock`: the blade as a microscope would see it, on the mock robot.

The blade is an L, as the bench photos show it: a plate up and to the left
of its corner on the mirrored picture, its edges sharp, turned a little, in
the light's window. The robot's pose puts the corner on a pixel through the
notebook's last map, so what a calibration measures can be compared with
what was put in. A frame is drawn unmirrored: `rig.Mirrored` turns it, as
the real one.
The upper camera is the main program's marker scene, which follows the
gantry, with the source dish drawn over the microscope (`DishScene`): its rim
for Take first overview to find, a slice in its middle; no grid, so nothing to
match the microscope by. The lower one a plain numbered picture.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..hardware.camera import BackgroundCamera
from ..hardware.mock import FakeVideoCapture, MarkerScene, MockRobot, open_scene_camera
from .calibration import PixelToRobot
from .rig import RESOLUTION, Mirrored

__all__ = [
    "DEVICE",
    "DEVICES",
    "DISH_CENTER",
    "TRUE_MAP",
    "DishScene",
    "l_corner",
    "mock_robot",
    "nozzle_frame",
    "open_mock_camera",
    "open_mock_microscope",
    "tool_frame",
]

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
SHARP_BLUR_PX = 0.5                  # the lens's own, at the focus
TOP_MM = 160.0
# The tool's points (`tool`), on the deck, mm: the corner from the axis and
# the needle's mouth from the corner (as on the bench photos); the mouth
# sharp 1 mm lower than the blade, the nozzle's end where the blade is.
CORNER_FROM_AXIS = (1.2, -0.8)
NEEDLE_FROM_CORNER = (-0.89, 0.72)
MOUTH_PX = (240, 140)                  # the mouth's dark ellipse's axes
MOUTH_TURN_DEG = 35.0
NOZZLE_HOLE_PX = 262                   # 1 mm across


# The source dish over the microscope: its middle where the microscope's
# picture's middle is (the gantry's pose there, as the upper camera follows
# it with no offset in the mock), its size the slices state's default.
DISH_CENTER = tuple(float(v) for v in TRUE_MAP.robot(RESOLUTION[0] / 2,
                                                     RESOLUTION[1] / 2))
DISH_DIAMETER_MM = 35.0
DISH_WALL_MM = 1.2
SLICE_MM = (7.0, 5.5)


class DishScene(MarkerScene):
    """The marker scene with the source dish drawn on the deck: the wall a
    dark ring, the bottom a little darker than the deck, a slice in its
    middle, all through the scene's own projection."""

    def __init__(self, *, center=DISH_CENTER,
                 diameter_mm: float = DISH_DIAMETER_MM, **kwargs):
        super().__init__(**kwargs)
        self.dish_center = np.asarray(center, dtype=float)
        self.dish_radius = diameter_mm / 2

    def _outline(self, radius_mm: float, gantry_xy) -> np.ndarray:
        angles = np.radians(np.arange(0.0, 360.0, 2.0))
        ring = self.dish_center + radius_mm * np.column_stack(
            (np.cos(angles), np.sin(angles)))
        return self.project(ring, gantry_xy)

    def render(self, gantry_xy) -> np.ndarray:
        frame = super().render(gantry_xy)
        shift = 4                         # cv2's fractional bits
        scale = float(1 << shift)

        def fill(points, gray):
            cv2.fillPoly(frame, [np.rint(points * scale).astype(np.int32)],
                         (gray, gray, gray), cv2.LINE_AA, shift)

        fill(self._outline(self.dish_radius, gantry_xy), 90)
        fill(self._outline(self.dish_radius - DISH_WALL_MM, gantry_xy), 205)
        half_x, half_y = SLICE_MM[0] / 2, SLICE_MM[1] / 2
        corners = self.dish_center + np.array(
            [(-half_x, -half_y), (half_x, -half_y), (half_x, half_y),
             (-half_x, half_y)])
        fill(self.project(corners, gantry_xy), 170)
        return frame


def mock_robot() -> MockRobot:
    """The mock robot, its tool on: `tool_on` False is the bare nozzle,
    as the operator takes the tool off whatever the robot knows."""
    robot = MockRobot(position=START, noise_mm=0.001, top_mm=TOP_MM)
    robot.tool_on = True
    return robot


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
    return cv2.GaussianBlur(frame, (0, 0), _sigma(off_mm))


def _sigma(off_mm: float) -> float:
    """The blur, px: the lens's own at the focus, growing either side, so
    the sharpest is a peak, not a flat top."""
    return float(np.hypot(SHARP_BLUR_PX, BLUR_PX_PER_MM * off_mm))


def _dark(frame: np.ndarray, center, half: int, draw,
          off_mm: float) -> np.ndarray:
    """`frame` with what `draw` puts on a mask about `center` (within
    `half` of it) made black, blurred as `off_mm` from its focus. Only that
    box is worked on, for speed."""
    sigma = _sigma(off_mm)
    reach = half + int(4 * sigma) + 2
    height, width = frame.shape[:2]
    x0, y0 = max(0, center[0] - reach), max(0, center[1] - reach)
    x1, y1 = min(width, center[0] + reach), min(height, center[1] + reach)
    if x0 >= x1 or y0 >= y1:
        return frame
    mask = np.zeros((y1 - y0, x1 - x0), np.float32)
    draw(mask, (center[0] - x0, center[1] - y0))
    if sigma >= 0.1:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    box = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = (box * (1.0 - mask[..., None])).astype(np.uint8)
    return frame


def tool_frame(frame_size, pose) -> np.ndarray:
    """A mirrored frame of the tool at `pose` (x, y, z): the L and the
    needle's mouth, each blurred as far as it is from its focus."""
    x, y, z = pose
    frame = l_corner(frame_size, TRUE_MAP.pixel(x, y))
    frame = _out_of_focus(frame, abs(z - FOCUS_Z))
    u, v = TRUE_MAP.pixel(x + NEEDLE_FROM_CORNER[0], y + NEEDLE_FROM_CORNER[1])
    center = (round(u), round(v))
    half = (MOUTH_PX[0] // 2, MOUTH_PX[1] // 2)
    if frame is not None and not frame.flags.writeable:
        frame = frame.copy()
    return _dark(frame, center, half[0], lambda mask, at: cv2.ellipse(
        mask, at, half, MOUTH_TURN_DEG, 0, 360, 1.0, -1, cv2.LINE_AA),
        abs(z - (FOCUS_Z - 1.0)))


def nozzle_frame(frame_size, pose) -> np.ndarray:
    """A mirrored frame of the bare nozzle at `pose`: its round hole on
    the light, sharp where the blade would be."""
    x, y, z = pose
    width, height = frame_size
    frame = cv2.add(np.full((height, width, 3), 200, np.uint8),
                    _grain((height, width, 3)))
    u, v = TRUE_MAP.pixel(x - CORNER_FROM_AXIS[0], y - CORNER_FROM_AXIS[1])
    center = (round(u), round(v))
    return _dark(frame, center, NOZZLE_HOLE_PX // 2, lambda mask, at: cv2.circle(
        mask, at, NOZZLE_HOLE_PX // 2, 1.0, -1, cv2.LINE_AA),
        abs(z - FOCUS_Z))


def _render(robot: MockRobot):
    def render(_index: int) -> np.ndarray:
        pose = robot.get_position(verbose=False)[0]
        at = (pose["x"], pose["y"], pose["z"])
        frame = (tool_frame(RESOLUTION, at) if getattr(robot, "tool_on", True)
                 else nozzle_frame(RESOLUTION, at))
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
        return open_scene_camera(robot, DishScene(image_size=MODES["upper"]),
                                 label=label)
    capture = FakeVideoCapture(*MODES["lower"], fps=5.0)
    return BackgroundCamera(capture, label=label, resolution=MODES["lower"],
                            warmup=1)

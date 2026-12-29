"""`--mock`: the blade as a microscope would see it, on the mock robot.

The blade is an L, as the bench photos show it: a plate up and to the left
of its corner on the mirrored picture, its edges sharp, turned a little, in
the light's window. The robot's pose puts the corner on a pixel through the
notebook's last map, so what a calibration measures can be compared with
what was put in. A frame is drawn unmirrored: `rig.Mirrored` turns it, as
the real one.
The upper camera is the main program's marker scene, which follows the
gantry, with the source dish drawn over the microscope (`DishScene`): its rim
for Take first overview to find, and a dry slice chopped into cuboids
(`MockSlice`, in deck millimeters) on its bottom. The microscope sees the same
slice from below, through `TRUE_MAP`, sharp (the membrane is in focus), lit,
and the tool over it as its shadow, which fades as the tool is raised out of
focus: at the overview position the slice alone, for Match the microscope and
Find grid. Near the focus it is the other way round, the slice fading out: on
the bench the blade is calibrated with no dish, and its cuts beside the blade
would pull the corner found. The upper camera has a little noise, as a real
one: on a flat picture the gradients' correlation finds anything. The
microscope has none, which a focus would score as sharpness. The two pictures are mirrors of each other here (the upper camera's
X runs against the deck's, the microscope's map's with it), so the mock
matches with `mirrored` (`OVERVIEW_MIRRORED`), not the bench's default. The
lower one a plain numbered picture.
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
    "OVERVIEW_MIRRORED",
    "TRUE_MAP",
    "DishScene",
    "MockSlice",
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
# The slice: its middle a little off the dish's, its half sizes, the chopper's
# pitch and the cuts' turn; how dark the tissue, its dots and its cuts are.
SLICE_CENTER = (DISH_CENTER[0] + 0.3, DISH_CENTER[1] - 0.2)
SLICE_HALF_MM = (3.6, 2.8)
SLICE_PITCH_MM = 0.4
SLICE_CUT_DEG = 3.0
TISSUE_INK = -35.0
CUT_INK = -40.0
CUT_WIDTH_MM = 0.015
DOT_INK = 14.0
DOT_MM = (0.02, 0.07)
# Blobs, broad and faint: what the upper camera, 7 times coarser, sees of
# the tissue to match by; too broad for the grid's thin lines.
BLOB_INK = 18.0
BLOB_MM = (0.12, 0.3)
# The microscope's own light, and how far over the focus the tool's shadow
# is still whole, and gone.
MICRO_LIGHT = 215.0
NOISE = 2.5                            # gray, the upper camera's
SHADOW_WHOLE_MM = 2.0
SHADOW_GONE_MM = 20.0
# The mock's upper picture is a mirror of the microscope's (see above).
OVERVIEW_MIRRORED = True
# The mock's upper camera's scale at the slice (`MarkerScene`'s): the deck's,
# the mock's slice lying on it, not the bench's far over it.
UPPER_MM_PER_PX = 0.02633


class MockSlice:
    """A dry slice on the dish's bottom, chopped at a fixed pitch, in deck
    millimeters: a patch of tissue, dots in it, the cuts across it. Drawn
    the same through either camera's deck-to-pixel map."""

    def __init__(self, center=SLICE_CENTER, half_mm=SLICE_HALF_MM,
                 pitch_mm: float = SLICE_PITCH_MM,
                 cut_deg: float = SLICE_CUT_DEG, seed: int = 3):
        rng = np.random.default_rng(seed)
        self.center = np.asarray(center, dtype=float)
        self.half = np.asarray(half_mm, dtype=float)
        self.pitch = float(pitch_mm)
        self.cut_deg = float(cut_deg)
        n = 2200
        radius = np.sqrt(rng.uniform(0, 1, n))
        angle = rng.uniform(0, 2 * np.pi, n)
        self.dots = self.center + np.column_stack(
            (radius * np.cos(angle) * self.half[0],
             radius * np.sin(angle) * self.half[1]))
        self.dot_r = rng.uniform(*DOT_MM, n)
        self.dot_ink = rng.uniform(-DOT_INK, DOT_INK, n)
        blobs = 260
        radius = np.sqrt(rng.uniform(0, 1, blobs))
        angle = rng.uniform(0, 2 * np.pi, blobs)
        blob_dots = self.center + np.column_stack(
            (radius * np.cos(angle) * self.half[0],
             radius * np.sin(angle) * self.half[1]))
        self.dots = np.vstack((blob_dots, self.dots))
        self.dot_r = np.concatenate((rng.uniform(*BLOB_MM, blobs), self.dot_r))
        self.dot_ink = np.concatenate(
            (rng.uniform(-BLOB_INK, BLOB_INK, blobs), self.dot_ink))

    def outline(self) -> np.ndarray:
        a = np.linspace(0, 2 * np.pi, 160)
        return self.center + np.column_stack((self.half[0] * np.cos(a),
                                              self.half[1] * np.sin(a)))

    def ink(self, size, to_pixel, mm_per_px: float) -> np.ndarray:
        """How much darker each pixel is for the slice (0 off it), through
        `to_pixel` (deck mm, n x 2 -> pixel)."""
        width, height = size
        shift, scale = 4, 16.0
        body = np.zeros((height, width), np.float32)
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.rint(to_pixel(self.outline()) * scale)
                            .astype(np.int32)], 255, cv2.LINE_AA, shift)
        centers = to_pixel(self.dots)
        radii = self.dot_r / mm_per_px
        seen = ((centers[:, 0] > -radii) & (centers[:, 0] < width + radii)
                & (centers[:, 1] > -radii) & (centers[:, 1] < height + radii))
        for (u, v), r, ink in zip(centers[seen], radii[seen],
                                  self.dot_ink[seen]):
            cv2.circle(body, (int(u * scale), int(v * scale)),
                       max(1, int(r * scale)), float(ink), -1, cv2.LINE_AA,
                       shift)
        thick = max(1, round(CUT_WIDTH_MM / mm_per_px))
        reach = float(np.hypot(*self.half)) + self.pitch
        for family in (0.0, 90.0):
            a = np.radians(self.cut_deg + family)
            along = np.array((np.cos(a), np.sin(a)))
            normal = np.array((-along[1], along[0]))
            count = int(reach // self.pitch) + 1
            for k in range(-count, count + 1):
                base = self.center + normal * (k + 0.37) * self.pitch
                ends = to_pixel(np.array((base - along * reach,
                                          base + along * reach)))
                cv2.line(body, tuple(np.int32(ends[0] * scale)),
                         tuple(np.int32(ends[1] * scale)), CUT_INK, thick,
                         cv2.LINE_AA, shift)
        return np.where(mask > 0, TISSUE_INK + body, 0.0).astype(np.float32)


_SLICE = MockSlice()
_MICRO_SLICE: dict = {}


def _micro_slice(size) -> np.ndarray:
    """The slice as the microscope shows it (mirrored twice, through
    `TRUE_MAP`): a fixed picture, made once."""
    if size not in _MICRO_SLICE:
        inverse = np.linalg.inv(TRUE_MAP.array[:, :2])
        offset = TRUE_MAP.array[:, 2]

        def to_pixel(points):
            return (np.asarray(points, float) - offset) @ inverse.T

        ink = _SLICE.ink(size, to_pixel, TRUE_MAP.mm_per_px)
        _MICRO_SLICE[size] = cv2.GaussianBlur(ink, (0, 0), 1.0)
    return _MICRO_SLICE[size]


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
        width, height = self.image_size
        ink = _SLICE.ink((width, height),
                         lambda points: self.project(points, gantry_xy),
                         self.mm_per_px)
        shaded = frame.astype(np.float32) + (ink + _noise(ink.shape))[..., None]
        return np.clip(shaded, 0, 255).astype(np.uint8)


_RNG = np.random.default_rng()


def _noise(shape) -> np.ndarray:
    return _RNG.standard_normal(shape, dtype=np.float32) * NOISE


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


def _shadow(off_mm: float) -> float:
    """How much of the tool's picture is seen, `off_mm` over its focus:
    whole near it, gone far over it, the slice's light in its place."""
    if off_mm <= SHADOW_WHOLE_MM:
        return 1.0
    return float(np.clip(1 - (off_mm - SHADOW_WHOLE_MM)
                         / (SHADOW_GONE_MM - SHADOW_WHOLE_MM), 0.0, 1.0))


def microscope_frame(frame_size, pose, *, tool_on: bool = True) -> np.ndarray:
    """The microscope's picture, as shown (mirrored twice): the slice, lit
    and in focus, the tool at `pose` over it."""
    seen = _shadow(abs(pose[2] - FOCUS_Z))
    width, height = frame_size
    if seen > 0.0:
        tool = (tool_frame(frame_size, pose) if tool_on
                else nozzle_frame(frame_size, pose))
        tool = seen * tool.astype(np.float32) + (1.0 - seen) * MICRO_LIGHT
    else:                     # far over the focus: a blur not worth drawing
        tool = np.full((height, width, 3), MICRO_LIGHT, np.float32)
    through = 1.0 + (1.0 - seen) * _micro_slice(tuple(frame_size)) / MICRO_LIGHT
    return np.clip(tool * through[..., None], 0, 255).astype(np.uint8)


def _render(robot: MockRobot):
    def render(_index: int) -> np.ndarray:
        pose = robot.get_position(verbose=False)[0]
        at = (pose["x"], pose["y"], pose["z"])
        shown = microscope_frame(RESOLUTION, at,
                                 tool_on=getattr(robot, "tool_on", True))
        # Drawn as shown, unmirrored here: `Mirrored` turns it back.
        return np.ascontiguousarray(shown[:, ::-1])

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

"""Slice picking's three cameras: the microscope, the upper and the lower.

The microscope stands still under the slice and is the one the map and a
click belong to (`calibration`). The upper camera rides on the gantry with
the tip. The lower one is the main program's tip calibration camera; here it
is to look at the washing plate with the brush, to count the cuboids in it
(SLICE_PLAN block 9). For now both are only looked at and saved from,
nothing measured on them.

Which attached device each one is lives in `slices.json` (`SliceState`), in
no profile, as everything here. Their modes are the bench's, as the main
program gives a new profile's cameras: the upper at 2592x1944, the lower at
4000x3000 with its focus through DirectShow (`CameraSpec.backend`), the
microscope at 1600x1200 mirrored, as it was calibrated. Only the camera
shown is open: three such streams at once is more than the USB takes.

The upper and the lower camera may be mounted turned (the bench's lower
camera is a quarter turn clockwise): their frames are turned as they are
read (`Rotated`), so the picture, a map made on it and the count all see
the same upright frame. The microscope is never turned here: its map, the
axis and the needle belong to its frames as they come.

No Qt here. Opening is blocking: the window runs it on a worker.
"""

from __future__ import annotations

import sys

import cv2

from ..hardware import devices
from ..hardware.camera import DEFAULT_FOCUS, CameraManager
from .rig import RESOLUTION, SliceRefused, open_microscope
from .store import SliceState

__all__ = ["LABELS", "MODES", "NAMES", "ROLES", "ROTATABLE", "ROTATIONS",
           "ROTATION_WORDS", "Rotated", "assign", "device_of", "mode_for",
           "open_camera", "rotated", "rotation_of", "set_devices",
           "set_rotation", "spec_for"]

ROLES = ("microscope", "upper", "lower")
NAMES = {"microscope": "Microscope", "upper": "Upper", "lower": "Lower"}
# The cameras' labels, as the main program's: `CameraView` keeps the
# crosshair off for a label with "under" in it.
LABELS = {"microscope": "microscope", "upper": "overview_cam",
          "lower": "underview_cam"}
MODES = {"microscope": RESOLUTION, "upper": (2592, 1944),
         "lower": (4000, 3000)}
_SPECS = {
    # role -> (crop, controls, capture backend). The lower camera is shown
    # whole, not at the main program's 0.5: the washing plate is not the
    # small disc in the middle of its field.
    "upper": (1.0, {"auto_exposure": "manual"}, None),
    "lower": (1.0, {"autofocus": 0.0, "focus": float(DEFAULT_FOCUS),
                    "auto_exposure": "manual"},
              "dshow" if sys.platform == "win32" else None),
}
# Where each role's device is kept in `SliceState`. The microscope's is
# `device`, as it was before there were three.
_FIELDS = {"microscope": "device", "upper": "upper_device",
           "lower": "lower_device"}


# Clockwise degrees a frame is turned by, and their words on screen.
ROTATIONS = (0, 90, 180, 270)
ROTATION_WORDS = {0: "Not rotated", 90: "90\u00b0 clockwise", 180: "180\u00b0",
                  270: "90\u00b0 counterclockwise"}
ROTATABLE = ("upper", "lower")
_TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
          270: cv2.ROTATE_90_COUNTERCLOCKWISE}
# What the lower camera's map is kept in: made on frames of one rotation.
_LOWER_MAP = ("lower_matrix", "lower_map_device", "lower_map_resolution",
              "lower_map_measured_at", "lower_map_z_mm")


class Rotated:
    """A camera whose frames are turned clockwise by `degrees` (90, 180 or
    270) as they are read; its resolution is the turned frame's. Anything
    else is the camera's own."""

    def __init__(self, camera, degrees: int):
        if degrees not in _TURNS:
            raise ValueError(degrees)
        self._camera = camera
        self.degrees = degrees

    def _turn(self, frame):
        return None if frame is None else cv2.rotate(frame,
                                                     _TURNS[self.degrees])

    def read(self):
        ok, frame = self._camera.read()
        return ok, self._turn(frame) if ok else frame

    def read_after(self, t: float, **kwargs):
        return self._turn(self._camera.read_after(t, **kwargs))

    def snapshot(self):
        return self._turn(self._camera.snapshot())

    @property
    def resolution(self) -> tuple[int, int]:
        w, h = self._camera.resolution
        return (h, w) if self.degrees in (90, 270) else (w, h)

    def __getattr__(self, name):
        return getattr(self._camera, name)


def rotation_of(state: SliceState, role: str) -> int:
    return int(state.rotations.get(role, 0)) if role in ROTATABLE else 0


def rotated(camera, degrees: int):
    """`camera` with its frames turned by `degrees`; itself for 0."""
    return camera if not degrees else Rotated(camera, degrees)


def set_rotation(state: SliceState, role: str, degrees: int) -> str:
    """`role`'s frames turned by `degrees` from now on. What was measured on
    the frames of the old rotation is not kept: the lower camera's map is
    forgotten (the answer says so), and the upper camera's is refused while
    an overview matched or taken on it is kept. The answer is the words
    for the operator, "" for nothing to say."""
    if role not in ROTATABLE or degrees not in ROTATIONS:
        raise ValueError((role, degrees))
    if rotation_of(state, role) == degrees:
        return ""
    if role == "upper" and (state.overview_match is not None
                            or state.slice_overview is not None):
        raise SliceRefused("The overview was taken at this rotation.")
    said = ""
    if role == "lower" and state.lower_matrix is not None:
        for field in _LOWER_MAP:
            setattr(state, field, None)
        said = "Calibrate the lower camera again."
    if degrees:
        state.rotations[role] = degrees
    else:
        state.rotations.pop(role, None)
    return said


def device_of(state: SliceState, role: str) -> str | None:
    return getattr(state, _FIELDS[role])


def set_devices(state: SliceState, chosen: dict) -> None:
    for role, name in chosen.items():
        setattr(state, _FIELDS[role], name)


def assign(current: dict, role: str, name: str) -> dict:
    """The devices of the roles after `name` is made `role`'s. A device is
    one role's at most: the role that had it gets `role`'s old device, as
    the main program's camera sheet swaps them. Only what changes is in the
    answer."""
    old = current.get(role)
    if old == name:
        return {}
    changed = {role: name}
    for other, device in current.items():
        if other != role and device == name:
            changed[other] = old
    return changed


def mode_for(role: str, sizes) -> tuple[int, int]:
    """The bench's mode when the device offers it, else the largest 4:3 one
    no wider, else the largest no wider, else the largest, as the main
    program chooses (`gui.session.new_camera_spec`): a mode the device does
    not offer opens at some other size. With no `sizes` (not read) the
    bench's."""
    wanted = MODES[role]
    sizes = sorted({(int(w), int(h)) for w, h in sizes},
                   key=lambda s: s[0] * s[1])
    if not sizes or wanted in sizes:
        return wanted
    narrower = [s for s in sizes if s[0] <= wanted[0]] or sizes
    four_three = [s for s in narrower if s[0] * 3 == s[1] * 4]
    return (four_three or narrower)[-1]


def spec_for(role: str, device_name: str, sizes=()) -> dict:
    """The `CameraManager` spec of the upper or lower camera on
    `device_name`."""
    crop, controls, backend = _SPECS[role]
    return {"device_name": device_name,
            "default_resolution": list(mode_for(role, sizes)),
            "fps": 30, "fourcc": "MJPG", "controls": dict(controls),
            "crop": crop, "backend": backend}


def _sizes(device_name: str) -> list[tuple[int, int]]:
    try:
        index = devices.find_device(device_name).index
    except devices.DeviceError:
        return []
    return [(m.width, m.height) for m in devices.device_modes(index)]


def open_camera(role: str, device_name: str):
    """`role`'s camera on the attached `device_name`. Blocking."""
    if role == "microscope":
        return open_microscope(device_name)
    label = LABELS[role]
    manager = CameraManager({label: spec_for(role, device_name,
                                             _sizes(device_name))})
    return manager.open(label, verbose=False)

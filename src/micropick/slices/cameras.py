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

No Qt here. Opening is blocking: the window runs it on a worker.
"""

from __future__ import annotations

import sys

from ..hardware import devices
from ..hardware.camera import DEFAULT_FOCUS, CameraManager
from .rig import RESOLUTION, open_microscope
from .store import SliceState

__all__ = ["LABELS", "MODES", "NAMES", "ROLES", "assign", "device_of",
           "mode_for", "open_camera", "set_devices", "spec_for"]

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

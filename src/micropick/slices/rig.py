"""The robot and the microscope, for Slice picking. No Qt: blocking calls, run
by the window on a worker under the robot's lease.

What `gui.session` is to the main program, cut down to one page. Moves go
through `workflows.motion.Motion`, and a click through `Motion.slide_to`
after `calibration.click_refusal`. A robot session is carried on with when
the robot has one that can be; a new one homes, so it waits for the
operator (`new_session`).
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np

from ..config.labware import LabwareError, resolve_definition
from ..config.schema import DeckModule
from ..hardware import labware, robot_clock, tips
from ..hardware.camera import CameraManager
from ..hardware.protocols import (
    lights_on,
    move_to,
    prepare_to_aspirate,
    require_ok,
    set_lights,
    xyz,
)
from ..hardware.robot_lease import RobotLease
from ..workflows import manual as moves
from ..workflows.jog import JogController, Reached
from ..workflows.motion import Motion, refusal
from . import (
    approach,
    calibration,
    check,
    cut,
    deck,
    drag,
    focus,
    limits,
    manual_tip,
    plate,
    recheck,
    records,
    surface,
    tool,
)
from . import (
    corner as corner_module,
)
from .calibration import CalibrationRefused, PixelToRobot
from .store import Placement, SliceState, save_state

__all__ = [
    "RESOLUTION",
    "Mirrored",
    "Rig",
    "SliceRefused",
    "Tip",
    "open_microscope",
]

log = logging.getLogger(__name__)

RESOLUTION = (1600, 1200)
# A robot session that can take commands.
REUSABLE_STATUSES = ("idle", "running", "paused")
# A current robot session the robot starts a new one over; any other is
# stopped first (the robot refuses with `RunAlreadyActive`).
ENDED_STATUSES = ("idle", "stopped", "failed", "succeeded")
# A request the robot does not answer in this long is given up on. The
# robot's own wait for a command has no end: a Drop in place it never
# finished held the program, every button gray, until the robot was
# switched off (2026-12-28).
ROBOT_TIMEOUT_S = 120.0
# How long a stopped robot session is waited for.
STOP_WAIT_S = 30.0
# A tip command is sent at least this far under the top (`_off_the_top`).
TIP_COMMAND_UNDER_TOP_MM = 30.0
# How long the robot is given to take a stop (`stop_now`).
STOP_NOW_TIMEOUT_S = 5.0
BLOW_OUT_RATE = 50.0
RETURN_ABOVE_MM = 10.0
DEFAULT_TIP_UL = 300.0
# How far the robot's length of the manual tip may be from the one asked.
LENGTH_TOL_MM = 0.05
# The notebook's wait after a move: at 4 µm a pixel the arm is still
# settling when the move ends.
SETTLE_S = 1.0
# A focus step is a short move straight down: a shorter wait after it.
FOCUS_SETTLE_S = 0.3
# The blades' angle changed this much since the last calibration: said.
BLADE_TURN_DEG = 1.0
FRAMES_AFTER_SETTLING = 2
# The upper camera counts as at the overview pose this near it; a pose
# saved farther from the old one loses the microscope's match.
OVERVIEW_AT_MM = 0.05
# The tool's end kept this far over the dish's top (the microscope's surface
# and the dish's height) at the overview pose: the tool stays on throughout.
DISH_CLEARANCE_MM = 5.0
# The tool counts as where Cut left it this near it, mm.
CUT_AT_TOL_MM = 0.05
# How long a picture for the pick-up's check is waited for.
CHECK_TIMEOUT_S = 10.0


class SliceRefused(RuntimeError):
    """Why something was not done, as a sentence for the operator."""


@dataclass(frozen=True)
class Tip:
    """As `gui.session.Tip`: `attached` None is "the robot's record could
    not be read", which is never "no tip"."""

    attached: bool | None
    slot: str | None = None
    well: str | None = None
    pickup: str | None = None
    length: float | None = None


class Mirrored:
    """A camera whose frames are mirrored left to right, as the microscope
    is shown and calibrated. One frame flipped once: `CameraView` knows a
    new frame by its being another object."""

    crop = 1.0

    def __init__(self, camera):
        self._camera = camera
        self.label = camera.label
        self._source = None
        self._flipped = None

    @property
    def resolution(self) -> tuple[int, int]:
        return self._camera.resolution

    @property
    def lost(self):
        return self._camera.lost

    def _mirror(self, frame):
        if frame is not self._source:
            self._source, self._flipped = frame, np.ascontiguousarray(
                frame[:, ::-1])
        return self._flipped

    def read(self):
        ok, frame = self._camera.read()
        return (True, self._mirror(frame)) if ok else (False, None)

    def read_after(self, t: float, *, skip: int = 0, timeout: float = 2.0):
        frame = self._camera.read_after(t, skip=skip, timeout=timeout)
        return np.ascontiguousarray(frame[:, ::-1])

    def close(self) -> None:
        self._camera.close()


def open_microscope(device_name: str) -> Mirrored:
    """The device, in the mode the map is measured in. Blocking. No fourcc:
    as the notebook opened it."""
    manager = CameraManager({"microscope": {
        "device_name": device_name, "default_resolution": list(RESOLUTION),
        "fourcc": None}})
    return Mirrored(manager.open("microscope", verbose=False))


class Rig:
    """See the module docstring."""

    def __init__(self, state: SliceState, *, api=None, host=None, port=31950,
                 mock: bool = False):
        self.state = state
        self.mock = mock
        self._host, self._port = host, port
        self.api = api
        self.motion = Motion(modules=self.platforms)
        self.lease = RobotLease()
        self.jog: JogController | None = None
        self.ready = False
        self.run_id: str | None = None
        self.labware: dict = {}
        self.tip = Tip(attached=None)
        self.lights: bool | None = None
        self.aspirated_at: tuple | None = None
        # Where Cut left the tool, and where Drag out took it.
        self.cut_at: tuple | None = None
        self.dragged_to: tuple | None = None
        # The microscope's picture before the cut, and what the pick-up
        # last made of it (`check`).
        self.before_cut: np.ndarray | None = None
        # The slice's drift found by the last cut's look again (`recheck`),
        # microscope pixels: what the grid's cells are moved by since.
        self.cut_shift_px: tuple[float, float] = (0.0, 0.0)
        self.last_deposit: records.Deposit | None = None
        self.pick_verdict: check.Verdict | None = None
        self._blown_out = False
        self._lock = threading.Lock()

    # -- the robot session ---------------------------------------------------

    @property
    def address(self) -> tuple[str | None, int]:
        return self._host, self._port

    def set_address(self, host: str, port: int) -> None:
        """Talk to the robot at `host`:`port` from the next look: the robot
        session of the old address is forgotten. The mock keeps its robot.
        Refused while a job has the robot."""
        if self.lease.busy:
            raise SliceRefused(self.lease.refusal)
        changed = (host, int(port)) != (self._host, self._port)
        self._host, self._port = host, int(port)
        if changed and not self.mock:
            self.api = None
            self.forget()
            self.lights = None
            log.info("robot address now %s:%d", host, port)

    def _client(self):
        if self.api is None:
            from opentrons_api import ot2_api
            self.api = ot2_api.OpentronsAPI(
                host=self._host,
                port=None if self._host and ":" in self._host else self._port,
                timeout=ROBOT_TIMEOUT_S)
            log.info("connecting to the robot at %s", self.api.BASE_URL)
        return self.api

    def _current_run(self) -> dict | None:
        data = json.loads(self._client().get_all_runs().text)["data"]
        return next((run for run in data if run.get("current")), None)

    def look(self) -> str:
        """"ready" or "needs home", carrying on with a session that can be.
        Moves nothing. Raises when the robot does not answer."""
        run = self._current_run()
        usable = run is not None and run.get("status") in REUSABLE_STATUSES
        if self.ready and (not usable or run.get("id") != self.run_id):
            log.info("the robot's session changed: starting over")
            self.forget()
        self.lights = lights_on(self.api)
        if self.ready:
            return "ready"
        if not usable or self.lease.busy:
            return "needs home"
        if not self.mock:
            self.api.get_run_info()
            labware.ensure_definitions(self.api, verbose=False)
            if not run.get("pipettes"):
                self.api.load_pipette()
        self._start(run)
        return "ready"

    def new_session(self) -> Reached:
        """A new robot session, homed, with the deck of the last one.
        Blocking; **moves the gantry**."""
        api = self._client()
        if self.mock:
            api.home_robot()
        else:
            # Each part timed into the log: a slow Home says where it waits
            # (the bench, 2026-12-28).
            took = []

            def timed(what, fn, *args, **kwargs):
                start = time.monotonic()
                result = fn(*args, **kwargs)
                took.append(f"{what} {time.monotonic() - start:.1f} s")
                return result

            log.info("%s", timed("clock", robot_clock.sync_clock, api))
            timed("last session", self._end_active_run, api)
            timed("new session", api.create_run, verbose=False)
            timed("definitions", labware.ensure_definitions, api,
                  verbose=False)
            timed("pipette", api.load_pipette, verbose=False)
            timed("home", api.home_robot, verbose=False)
            log.info("home and connect: %s", ", ".join(took))
        self.forget()
        self._start(self._current_run())
        wanted = dict(self.state.deck)
        missing = []
        for slot, load_name in wanted.items():
            if slot not in self.labware:
                try:
                    self.load(load_name, int(slot))
                except (LabwareError, SliceRefused) as exc:
                    # One labware the robot refuses leaves the session
                    # homed and the rest loaded: said, not a failed Home.
                    log.error("slot %s: %s", slot, exc)
                    missing.append(slot)
        if missing:
            slots = ", ".join(sorted(missing, key=int))
            return Reached(xyz(api), f"Robot homed. Not loaded: slot {slots} "
                                     f"(see the log).")
        return Reached(xyz(api), "Robot homed.")

    def stop_now(self) -> bool:
        """The robot told to stop at once: its session stopped, which the
        robot does in the middle of a move, whatever command it is on. The
        session ends with it (the tip and labware it holds; a look then
        finds it not usable, and Home starts a new one). Sent past the hold
        and with its own short wait, from any thread: a job waiting on the
        robot does not hold it. The operator asked for a stop that stops
        before a crash (2026-12-28). In the mock, a new run: the robot
        restarted. Returns whether the robot took it."""
        api, run_id = self.api, self.run_id
        if api is None or run_id is None:
            return False
        if self.mock:
            api.create_run()
            log.warning("stop: the mock robot's session ended")
            return True
        import requests
        try:
            response = requests.post(
                f"{api.BASE_URL}/runs/{run_id}/actions", headers=api.HEADERS,
                json={"data": {"actionType": "stop"}},
                timeout=STOP_NOW_TIMEOUT_S)
        except requests.RequestException as exc:
            log.error("stop: the robot did not take it: %s", exc)
            return False
        if not 200 <= response.status_code < 300:
            log.error("stop: the robot refused it: %s", response.text)
            return False
        log.warning("stop: robot session %s stopped at once", run_id)
        return True

    def _last_command_error(self) -> str:
        """The error of the robot session's last command, in its words, or
        "" (none, the mock, or no answer). Moves nothing."""
        api, run_id = self.api, self.run_id
        if self.mock or api is None or run_id is None:
            return ""
        import requests
        try:
            commands = requests.get(
                f"{api.BASE_URL}/runs/{run_id}/commands",
                params={"pageLength": 1}, headers=api.HEADERS,
                timeout=STOP_NOW_TIMEOUT_S).json().get("data") or []
        except Exception as exc:                     # noqa: BLE001
            log.warning("the robot's last command: %s", exc)
            return ""
        error = (commands[-1] if commands else {}).get("error") or {}
        if not isinstance(error, dict):
            return str(error)
        return " ".join(str(part) for part in (
            error.get("errorType"), error.get("detail")) if part)

    def _end_active_run(self, api) -> None:
        """The robot's current session stopped, when it is one the robot
        will not start another over: a command it never finished keeps it
        running. The robot stops what it does. Blocking."""
        import requests
        run = self._current_run()
        if run is None or run.get("status") in ENDED_STATUSES:
            return
        log.warning("robot session %s is %s: stopping it", run.get("id"),
                    run.get("status"))
        if run.get("status") != "stop-requested":
            response = requests.post(
                f"{api.BASE_URL}/runs/{run['id']}/actions",
                headers=api.HEADERS, json={"data": {"actionType": "stop"}},
                timeout=ROBOT_TIMEOUT_S)
            if not 200 <= response.status_code < 300:
                log.error("stopping robot session %s: %s", run.get("id"),
                          response.text)
                raise SliceRefused("The robot's last session could not be "
                                   "stopped. Switch the robot off and on.")
        deadline = time.monotonic() + STOP_WAIT_S
        while True:
            run = self._current_run()
            if run is None or run.get("status") in ENDED_STATUSES:
                log.info("robot session stopped")
                return
            if time.monotonic() > deadline:
                raise SliceRefused("The robot's last session did not stop. "
                                   "Switch the robot off and on.")
            time.sleep(0.5)

    def _start(self, run: dict) -> None:
        self.run_id = run.get("id")
        self.motion.set_robot(self.api)
        self.jog = JogController(self.api, limits=self.jog_limits())
        self._register_platforms()
        self.labware = labware.loaded_labware(self.api)
        self.read_tip()
        self.ready = True
        log.info("robot session %s: %s", self.run_id,
                 ", ".join(f"slot {s} {e.load_name}"
                           for s, e in sorted(self.labware.items())) or "empty")

    def forget(self) -> None:
        self.ready = False
        self.run_id = None
        self.jog = None
        self.labware = {}
        self.tip = Tip(attached=None)
        self.aspirated_at = None
        self.cut_at = self.dragged_to = None
        self.before_cut = self.pick_verdict = None

    def pose(self) -> tuple[float, float, float]:
        return xyz(self.api)

    def _reached(self, said: str | None = None) -> Reached:
        return Reached(self.pose(), said)

    def toggle_lights(self) -> None:
        """From what the robot reports, not from what the button showed.
        Moves nothing, so no lease."""
        found = lights_on(self.api)
        if found is None:
            raise SliceRefused("The lights cannot be read.")
        set_lights(self.api, not found)
        self.lights = lights_on(self.api)
        log.info("lights %s", "on" if self.lights else "off")

    # -- platforms and labware -----------------------------------------------

    def platforms(self) -> list[DeckModule]:
        slots = self.state.platform_slots
        height = self.state.platform_height_mm
        if not slots or height <= 0:
            return []
        return [DeckModule(slots=list(slots), offset=[0.0, 0.0, height],
                           name="Platform")]

    def _register_platforms(self) -> None:
        # Replaced, not added to: the wrapper refuses a slot it already has.
        self.api.slot_offsets = {"data": []}
        for module in self.platforms():
            self.api.add_slot_offsets(list(module.slots), tuple(module.offset))
        if self.jog is not None:
            self.jog.limits = self.jog_limits()

    def set_platforms(self, slots: list[int], height_mm: float) -> None:
        """A platform's height attaches to labware as it is loaded, so what
        stands in a slot that changed is loaded again. Moves nothing."""
        changed = set(slots) ^ set(self.state.platform_slots)
        if height_mm != self.state.platform_height_mm:
            changed |= set(slots) | set(self.state.platform_slots)
        self.state.platform_slots = sorted(slots)
        self.state.platform_height_mm = float(height_mm)
        self._save()
        self._register_platforms()
        for slot in sorted(changed):
            entry = self.labware.get(str(slot))
            if entry is not None:
                self.load(entry.load_name, slot)

    def _rack_in_use(self, slot: int) -> None:
        if self.tip.attached and self.tip.slot == str(slot):
            raise SliceRefused(f"The tip on came from slot {slot}: drop it "
                               f"first.")

    def definition(self, load_name: str):
        """A load name's definition: the manual tip's rack is made here
        (`manual_tip`), anything else read as the main program reads it."""
        return (manual_tip.definition_of(load_name)
                or resolve_definition(load_name))

    def load(self, load_name: str, slot: int) -> None:
        """Tell the robot session what stands in `slot`, replacing what it
        held (a device standing there included), and load it into every new
        one. Moves nothing."""
        self._put(self.definition(load_name), slot)
        if self.state.deck.get(str(slot)) != load_name:
            self.state.placements.pop(str(slot), None)
        self.state.deck[str(slot)] = load_name
        self._take_device_from(slot)
        self._save()

    def _take_device_from(self, slot: int) -> None:
        for device in deck.DEVICES:
            if deck.slot_of(self.state, device) == slot:
                setattr(self.state, f"{device}_slot", None)

    def place_device(self, device: str, slot: int) -> None:
        """`device` (`deck.DEVICES`) in `slot`, out of the slot it stood in,
        what stood in `slot` taken off. Moves nothing."""
        if device not in deck.DEVICES:
            raise ValueError(device)
        if slot not in deck.SLOTS:
            raise SliceRefused(f"Slot {slot} takes no {deck.NAMES[device]}.")
        problem = deck.refusal(device, slot)
        if problem:
            raise SliceRefused(problem)
        if str(slot) in self.state.deck or str(slot) in self.labware:
            self.unload(slot)
        self._take_device_from(slot)
        setattr(self.state, f"{device}_slot", slot)
        self._save()
        log.info("%s in slot %d", deck.NAMES[device], slot)

    def set_slot(self, slot: int, contents: str, platform: bool) -> None:
        """What stands in `slot` (`deck.contents`: a device, a load name or
        "" for nothing) and whether on a platform, each changed only if it
        differs. Moves nothing."""
        if slot not in deck.SLOTS:
            raise SliceRefused(f"Slot {slot} takes nothing.")
        slots = set(self.state.platform_slots)
        if platform != (slot in slots):
            self.set_platforms(sorted(slots ^ {slot}),
                               self.state.platform_height_mm)
        if contents == deck.contents(self.state, slot):
            return
        if contents in deck.DEVICES:
            self.place_device(contents, slot)
        elif contents:
            self.load(contents, slot)
        else:
            self.unload(slot)

    def set_heights(self, platform_mm: float, microscope_mm: float,
                    lower_camera_mm: float) -> None:
        """The platforms' height and the devices' surfaces. Moves
        nothing."""
        state = self.state
        for device, z in ((deck.MICROSCOPE, microscope_mm),
                          (deck.LOWER_CAMERA, lower_camera_mm)):
            if float(z) != surface.surface(state, device):
                # Typed over a measurement: it is as typed now.
                setattr(state, f"{device}_surface_mm", float(z))
                setattr(state, f"{device}_surface_at", None)
        if float(platform_mm) != state.platform_height_mm:
            self.set_platforms(state.platform_slots, platform_mm)
        else:
            self._save()

    # -- the surfaces (SLICE_PLAN §9, step 4) ---------------------------------

    def to_surface(self, device: str, pixel_map=None, size=None) -> Reached:
        """The tool over `device`'s surface (`surface.over`), at
        `surface.ABOVE_MM` over the Z it is taken at (`surface.reference`:
        the calibration's where that is higher than the one stored)."""
        if self.tip.attached is not True:
            raise SliceRefused("Put the tool on first.")
        if deck.slot_of(self.state, device) is None:
            raise SliceRefused(f"Put the {deck.NAMES[device].lower()} on the "
                               f"deck first.")
        xy = surface.over(self.state, device, pixel_map, size)
        z = surface.reference(self.state, device)[0] + surface.ABOVE_MM
        self._checked((*xy, z))
        return Reached(tuple(self._tip_to(xy, z)),
                       f"Over the {deck.NAMES[device].lower()}.")

    def step_z(self, sign: int, mm: float) -> Reached:
        """The tool `mm` up (1) or down (-1), as a jog step: one Undo."""
        result = self.jog.move("z", sign, distance=mm)
        if not result.ok:
            raise SliceRefused(result.reason)
        return Reached(result.position or self.jog.position)

    def save_surface(self, device: str) -> Reached:
        """The tool's Z now as `device`'s surface, then the tool straight
        up."""
        if self.tip.attached is not True:
            raise SliceRefused("Put the tool on first.")
        z = float(self.pose()[2])
        setattr(self.state, f"{device}_surface_mm", round(z, 2))
        setattr(self.state, f"{device}_surface_at", datetime.now(timezone.utc))
        self._save()
        pose = tuple(self.motion.rise())
        return Reached(pose, f"{deck.NAMES[device]} surface: Z {z:.2f} mm.")

    def deck_problems(self) -> list[str]:
        """`deck.problems` of the robot session; none while there is none."""
        if not self.ready:
            return []
        rack = {entry.load_name for entry in self.labware.values()
                if manual_tip.is_manual(entry.load_name)}
        return deck.problems(self.state, self.labware, ignore=tuple(rack))

    def _put(self, definition, slot: int):
        """`definition` into `slot` of the robot session, replacing what it
        held. Returns its entry. Moves nothing."""
        if not 1 <= slot <= 11:
            raise SliceRefused(f"Slot {slot} takes no labware.")
        self._rack_in_use(slot)
        load_name = definition.load_name
        current = self.labware.get(str(slot))
        if current is not None:
            self.api.move_labware(current.labware_id, "offDeck", verbose=False)
        if definition.source == "local" and not self.mock:
            labware.upload_definition(self.api, definition)
        self._register_platforms()
        try:
            labware.load_labware(self.api, load_name, slot,
                                 namespace=definition.namespace,
                                 version=definition.version, verbose=False)
        except AssertionError as exc:
            # The wrapper asserts and drops the robot's answer: the
            # robot's reason is its last command's error.
            said = self._last_command_error()
            log.error("loading %s into slot %d failed: %s; the robot said: %s",
                      load_name, slot, exc, said or "nothing")
            raise SliceRefused(
                f"The robot did not load {load_name} in slot {slot}"
                + (f": {said}" if said else ".")) from exc
        self.labware = labware.loaded_labware(self.api)
        entry = self.labware.get(str(slot))
        if entry is None:
            raise SliceRefused(f"The robot does not report {load_name} in "
                               f"slot {slot}.")
        if slot in self.state.platform_slots and (
                entry.offset is None or abs(
                    entry.offset[2] - self.state.platform_height_mm) > 1e-6):
            raise SliceRefused(f"The platform's height did not attach to "
                               f"{load_name} in slot {slot}: do not use it.")
        log.info("loaded %s into slot %d", load_name, slot)
        return entry

    def unload(self, slot: int) -> None:
        self._rack_in_use(slot)
        current = self.labware.get(str(slot))
        if current is not None:
            self.api.move_labware(current.labware_id, "offDeck", verbose=False)
        self.labware = labware.loaded_labware(self.api)
        self.state.deck.pop(str(slot), None)
        self.state.placements.pop(str(slot), None)
        self._take_device_from(slot)
        self._save()

    def tip_racks(self) -> list:
        """(slot, entry) of each tip rack on the deck."""
        return [(slot, entry) for slot, entry in sorted(self.labware.items())
                if self.definition(entry.load_name).is_tiprack]

    def plates(self) -> list:
        """As `Session.plates`: (slot, entry, definition) of all but racks."""
        held = ((slot, entry, self.definition(entry.load_name))
                for slot, entry in sorted(self.labware.items()))
        return [item for item in held if not item[2].is_tiprack]

    # -- the tip -------------------------------------------------------------

    def read_tip(self) -> Tip:
        """From the robot's command log, as `Session.read_tip`."""
        if self.mock:
            held = self.api.tip
            count = sum(1 for call in self.api.calls
                        if call[0] == "pick_up_tip")
            state = (tips.TipState(True, held[0], held[1], f"mock-{count}")
                     if held else tips.TipState(False))
        else:
            try:
                state = tips.tip_state(self.api, self.run_id)
            except Exception as exc:                 # noqa: BLE001
                log.warning("could not read the tip state: %s", exc)
                state = tips.TipState.unknown()
        slot = well = None
        length = state.length
        if state.attached and state.labware_id:
            for entry in self.labware.values():
                if entry.labware_id == state.labware_id:
                    slot, well = entry.slot, state.well
                    if length is None:
                        length = self._nominal_length(entry.load_name)
        self.tip = Tip(state.attached, slot, well, state.pickup, length)
        # A record not read says nothing of the count.
        if state.attached is not None:
            if not state.attached or state.pickup != self.state.tip_pickup:
                self.state.in_tip_ul = 0.0
                self.aspirated_at = None
            self.state.tip_pickup = state.pickup if state.attached else None
            self._save()
        self.motion.tip_changed(self.tip)
        if self.jog is not None:
            self.jog.limits = self.jog_limits()
        return self.tip

    @property
    def tip_capacity(self) -> float:
        """What the tip on holds, by its rack; 300 µl when not known."""
        entry = self.labware.get(self.tip.slot or "")
        if entry is None:
            return DEFAULT_TIP_UL
        try:
            wells = self.definition(entry.load_name).data.get("wells", {})
        except LabwareError:
            return DEFAULT_TIP_UL
        volume = next(iter(wells.values()), {}).get("totalLiquidVolume")
        return float(volume) if volume else DEFAULT_TIP_UL

    def _nominal_length(self, load_name: str) -> float | None:
        """The length below the nozzle when the robot's record does not say:
        for the manual tip's rack its tipLength less the overlap last seen,
        else the rack's whole tipLength (`tips.nominal_tip_length`)."""
        rack = manual_tip.definition_of(load_name)
        if rack is None:
            return tips.nominal_tip_length(load_name)
        return round(rack.data["parameters"]["tipLength"]
                     - self.state.manual_tip_overlap_mm, 2)

    def register_manual_tip(self, length_mm: float) -> Reached:
        """Tell the robot that a tip of `length_mm` below the nozzle was put
        on by hand: a pickUpTip of the manual tip's rack where the head
        stands (`manual_tip`), its press going down `manual_tip.press_mm`
        and back. Near the top the head first comes down (`_off_the_top`).
        Refused over a tip the robot holds, a tip state not known, or a
        press that would take the tool's end under what is below it.
        **Moves the head down by the press and back.**"""
        low, high = manual_tip.LENGTH_RANGE_MM
        length_mm = float(length_mm)
        if not low <= length_mm <= high:
            raise SliceRefused(f"The tip length has to be {low:g} to "
                               f"{high:g} mm.")
        if self.read_tip().attached is not False:
            raise SliceRefused("A tip is already on." if self.tip.attached
                               else "The tip state cannot be read.")
        state = self.state
        rack_length = manual_tip.rack_tip_length(length_mm,
                                                 state.manual_tip_overlap_mm)
        slot = state.manual_tip_slot
        press = self._press_mm()
        pressed_from = self._off_the_top()
        x, y, z = (float(v) for v in pressed_from)
        lowest = z - length_mm - press           # the tool's end, pressed
        floor, what = self.jog_limits().floor(x, y)
        floor = max(floor, 0.0)
        if lowest < floor:
            raise SliceRefused(
                f"The press goes {press:.0f} mm down: raise the tool "
                f"{floor - lowest:.0f} mm first"
                + (f", over the {what}." if what else "."))
        log.info("manual tip: pressed at nozzle Z %.2f, %.2f mm down, the "
                 "tool's end to Z %.2f at the lowest", z, press, lowest)
        entry = self._put(manual_tip.definition(rack_length), slot)
        offset = manual_tip.pick_up_offset(pressed_from, slot,
                                           entry.offset or (0.0, 0.0, 0.0))
        try:
            # Straight there first: the pick-up then starts in its own
            # well, and no arc of the robot's takes the head up over the
            # deck.
            require_ok(self.api.move_to_well(
                entry.labware_id, manual_tip.WELL, offset=offset,
                force_direct=True, verbose=False), "register the manual tip")
            require_ok(self.api.pick_up_tip(entry.labware_id, manual_tip.WELL,
                                            offset, verbose=False),
                       "register the manual tip")
        finally:
            self.read_tip()
        log.info("manual tip: the tool's end at Z %.2f after the pick-up",
                 self.pose()[2])
        state.manual_tip_length_mm = length_mm
        said = f"Manual tip on: {length_mm:.2f} mm."
        held = self.tip.length
        if held is not None and abs(held - length_mm) > LENGTH_TOL_MM:
            # The robot's own overlap: exact the next time.
            state.manual_tip_overlap_mm = round(rack_length - held, 2)
            said = (f"Manual tip on: the robot holds {held:.2f} mm, not "
                    f"{length_mm:.2f}.")
            log.warning("manual tip: the robot holds %.2f mm for %.2f asked; "
                        "overlap now %.2f mm", held, length_mm,
                        state.manual_tip_overlap_mm)
        self._save()
        return self._reached(said)

    def _off_the_top(self) -> tuple[float, float, float]:
        """The head straight down to `TIP_COMMAND_UNDER_TOP_MM` under the
        top of its envelope when it stands above that, else left where it
        is; the pose then. A pickUpTip or dropTipInPlace sent at the top
        (where a home leaves the head) was never finished by the robot,
        which then answered nothing until switched off (2026-12-28)."""
        pose = self.pose()
        top = float(self.motion.envelope.z[1])
        under = top - TIP_COMMAND_UNDER_TOP_MM
        if float(pose[2]) <= under:
            return tuple(float(v) for v in pose)
        log.info("tip command: Z %.2f is near the top, down to Z %.2f first",
                 pose[2], under)
        return tuple(float(v) for v in self.motion.to_height(under))

    def _press_mm(self) -> float:
        """How far the pick-up presses, from the attached pipette's settings
        on the robot (`manual_tip.press_mm`). Moves nothing."""
        if self.mock:
            return manual_tip.press_mm(None)
        import requests
        api = self._client()
        try:
            attached = requests.get(f"{api.BASE_URL}/pipettes",
                                    headers=api.HEADERS,
                                    timeout=ROBOT_TIMEOUT_S).json()
            serial = (attached.get("left") or {}).get("id")
            settings = requests.get(f"{api.BASE_URL}/settings/pipettes",
                                    headers=api.HEADERS,
                                    timeout=ROBOT_TIMEOUT_S).json()
            fields = (settings.get(serial) or {}).get("fields")
        except Exception as exc:                     # noqa: BLE001
            log.warning("the pipette's pick-up settings: %s", exc)
            fields = None
        press = manual_tip.press_mm(fields)
        if not fields:
            log.warning("the pipette's pick-up settings not read: a press "
                        "of %.1f mm taken", press)
        return press

    def drop_in_place(self) -> Reached:
        self._off_the_top()
        try:
            require_ok(self.api.drop_tip_in_place(verbose=False), "drop tip")
        finally:
            self.read_tip()
        return self._reached("Tip dropped.")

    def drop_in_trash(self) -> Reached:
        self.motion.raise_tip()
        try:
            if self.mock:
                self.api.move_to_trash()
                self.api.drop_tip_in_place()
            else:
                tips.drop_tip_in_trash(self.api)
        finally:
            self.read_tip()
        return self._reached("Tip dropped in the trash.")

    # -- liquid --------------------------------------------------------------

    def _need_tip(self) -> None:
        if self.tip.attached is not True:
            raise SliceRefused("Put a tip on first.")

    def aspirate(self, volume: float, flow_rate: float) -> Reached:
        self._need_tip()
        held = self.state.in_tip_ul
        room = self.tip_capacity - held
        if volume > room + 1e-6:
            raise SliceRefused(f"Only {room:g} µl more fit in the tip.")
        if self._blown_out:
            prepare_to_aspirate(self.api)
            self._blown_out = False
        moves.aspirate(self.api, volume, flow_rate)
        self._set_in_tip(held + volume)
        self.aspirated_at = self.pose()
        return Reached(self.aspirated_at, f"Aspirated {volume:g} µl.")

    def dispense(self, volume: float, flow_rate: float) -> Reached:
        self._need_tip()
        held = self.state.in_tip_ul
        if held <= 0:
            raise SliceRefused("The tip is empty.")
        if volume > held + 1e-6:
            raise SliceRefused(f"Only {held:g} µl in the tip.")
        moves.dispense(self.api, volume, flow_rate)
        self._set_in_tip(held - volume)
        return self._reached(f"Dispensed {volume:g} µl.")

    def blow_out(self) -> Reached:
        self._need_tip()
        require_ok(self.api.blow_out_in_place(BLOW_OUT_RATE), "blow out")
        self._blown_out = True
        self._set_in_tip(0.0)
        return self._reached("Blown out.")

    def _set_in_tip(self, ul: float) -> None:
        self.state.in_tip_ul = max(0.0, float(ul))
        self._save()

    # -- moves ---------------------------------------------------------------

    def _tip_to(self, xy, z: float) -> np.ndarray:
        """`Motion.tip_to`, the way down slowing as it nears `z`
        (`approach`): at the robot's speed to `approach.FAR_MM` over it,
        then `_down_to`. Returns the pose reached."""
        z = float(self.motion.reachable((*xy, z))[2])
        reached = self.motion.tip_to(xy, z + approach.FAR_MM)
        if reached[2] - z < approach.TOL_MM:
            return reached
        return self._down_to(z)

    def _to_height(self, z: float) -> np.ndarray:
        """`Motion.to_height`, down slowing as it nears `z`."""
        return self._down_to(float(self.motion.reachable(
            (*self.pose()[:2], z))[2]))

    def _down_to(self, z: float) -> np.ndarray:
        """Straight down where the tool stands to `z`, in the moves of
        `approach.segments`; up, one move (`Motion.to_height`). Returns the
        pose reached."""
        x, y, now = (float(v) for v in xyz(self.api))
        if z >= now:
            return self.motion.to_height(z)
        reached = np.array((x, y, now))
        for height, speed in approach.segments(now, z):
            reached = move_to(self.api, (x, y, height), min_z_height=1.0,
                              force_direct=True, speed=speed)
        return reached

    # -- cutting a cuboid free (`cut`, SLICE_PLAN §9) --------------------------

    def cut_settings(self) -> cut.Settings:
        state = self.state
        return cut.Settings(thickness_mm=state.slice_thickness_mm,
                            layer_mm=state.cut_layer_mm,
                            wiggle_mm=state.cut_wiggle_mm,
                            press_mm=state.cut_press_mm,
                            speed_mm_s=state.cut_speed_mm_s,
                            lift_mm=state.cut_lift_mm)

    def cut_free(self, xy, *, cancel: threading.Event, camera=None,
                 target: recheck.Target | None = None) -> Reached:
        """The L's corner to `xy` (a cuboid's bottom right) over the slice,
        slowing down to its top, then the layers of `cut.plan` to just
        under the membrane (the calibration's height: the blade is sharp on
        the membrane) and `lift_mm` up. Stopped or failed, the tool goes
        straight up, slowly first. With `camera`, the picture before is
        taken first, the tool at the travel height (`check`); with `target`
        too, the cuboid's neighborhood is looked for in it and the corner
        moved by the drift (`recheck`, step 1). **Moves the tool down.**"""
        if self.tip.attached is not True:
            raise SliceRefused("Put the tool on first.")
        membrane = self.state.map_z_mm
        if membrane is None:
            raise SliceRefused("Calibrate first: the membrane is at the "
                               "calibration's height.")
        settings = self.cut_settings()
        top = membrane + settings.thickness_mm

        def planned(xy):
            moves = cut.plan(xy, membrane, settings)
            for pose in ((*xy, top), *((m.x, m.y, m.z) for m in moves)):
                self._checked(pose)
            return moves

        moves = planned(xy)
        done = False
        self.before_cut = self.pick_verdict = None
        self.cut_shift_px = (0.0, 0.0)
        drifted = ""
        try:
            if camera is not None:
                self.motion.rise()
                self.before_cut = self._frame_at(camera, SETTLE_S,
                                                 CHECK_TIMEOUT_S)
                if target is not None:
                    xy, drifted = self._drift_corrected(target)
                    moves = planned(xy)
            self._tip_to(xy, top)
            for move in moves:
                if cancel.is_set():
                    raise SliceRefused("Stopped. The tool is raised.")
                move_to(self.api, (move.x, move.y, move.z), min_z_height=1.0,
                        force_direct=True, speed=move.speed)
            done = True
        finally:
            if not done:
                try:
                    self.motion.rise(slowly=True)
                except Exception as exc:             # noqa: BLE001
                    log.warning("could not raise the tool: %s", exc)
        bottom = membrane - settings.press_mm
        reached = self._reached(f"{drifted}Cut down to Z {bottom:.2f}, "
                                f"raised {settings.lift_mm:g} mm.")
        self.cut_at = tuple(float(v) for v in reached.pose)
        return reached

    def _drift_corrected(self, target: recheck.Target):
        """Step 1: the corner of `target` where the picture before the cut
        has it; the drift kept (`cut_shift_px`) and said when there is one.
        Not found, nothing is cut."""
        pixel_map = target.pixel_map
        try:
            found = recheck.drift(target.frame, self.before_cut,
                                  target.corners, pixel_map.mm_per_px)
        except recheck.NotFound as exc:
            raise SliceRefused(str(exc)) from exc
        self.cut_shift_px = found.shift
        u, v = np.asarray(target.corners[2], dtype=float) + found.shift
        xy = tuple(float(c) for c in pixel_map.robot(u, v))
        mm = math.hypot(*found.shift) * pixel_map.mm_per_px
        log.info("drift since the grid: %.1f, %.1f px (%.3f mm), match %.2f",
                 *found.shift, mm, found.score)
        return xy, (f"Drifted {mm * 1000:.0f} µm. " if mm >= 0.005 else "")

    def drag_settings(self) -> drag.Settings:
        state = self.state
        return drag.Settings(max_mm=state.drag_max_mm,
                             reach_mm=state.suction_reach_mm,
                             speed_mm_s=state.drag_speed_mm_s,
                             blade_mm=state.blade_mm,
                             zigzag_mm=state.drag_zigzag_mm,
                             zigzag_step_mm=state.drag_zigzag_step_mm)

    def drag_out(self, xy, via=()) -> Reached:
        """The tool across to `xy` at its height, through the points `via`
        (`drag.zigzag`'s staircase), at the drag's speed: the cuboid cut
        last pushed out by the blades (`drag`). Only from where Cut left the
        tool. **Moves the tool across.**"""
        at = self.cut_at
        pose = self.pose()
        if at is None or max(abs(a - b) for a, b in zip(at, pose)) \
                > CUT_AT_TOL_MM:
            raise SliceRefused("Cut first.")
        settings = self.drag_settings()
        way = float(np.hypot(xy[0] - pose[0], xy[1] - pose[1]))
        if way > settings.max_mm + CUT_AT_TOL_MM:
            raise SliceRefused(f"A drag is {settings.max_mm:g} mm at most.")
        points = [*via, xy]
        for point in points:
            if float(np.hypot(point[0] - pose[0], point[1] - pose[1])) \
                    > settings.max_mm + CUT_AT_TOL_MM:
                raise SliceRefused(f"A drag is {settings.max_mm:g} mm at "
                                   f"most.")
            self._checked((*point, pose[2]))
        for point in points:
            reached = move_to(self.api, (float(point[0]), float(point[1]),
                                         float(pose[2])),
                              min_z_height=1.0, force_direct=True,
                              speed=settings.speed_mm_s)
        if via:
            log.info("drag: %d steps left and up in turn, then straight",
                     len(via))
        self.cut_at = None
        self.dragged_to = tuple(float(v) for v in reached)
        return Reached(self.dragged_to, f"Dragged {way:.2f} mm.")

    def pick_settings(self) -> dict:
        state = self.state
        return {"volume": state.pick_volume_ul, "flow": state.pick_flow_ul_s,
                "rise_mm": state.pick_rise_mm,
                "rise_speed": state.pick_rise_speed_mm_s,
                "retries": state.pick_retries}

    def pick_up(self, *, cancel: threading.Event, camera=None,
                regions: check.Regions | None = None,
                name: str = "The cuboid") -> Reached:
        """Steps 7 and 8: aspirate where Drag out left the tool, rise slowly
        out of the liquid, then to the travel height; with `camera` and the
        picture before the cut, the two compared (`check.compare`) and,
        while the cuboid lies where it was dragged, down there again and
        aspirated again, `pick_retries` times at most. What it made of it
        is `pick_verdict` (None unchecked). **Moves the tool down.**"""
        at = self.dragged_to
        pose = self.pose()
        if at is None or max(abs(a - b) for a, b in zip(at, pose)) \
                > CUT_AT_TOL_MM:
            raise SliceRefused("Drag out first.")
        settings = self.pick_settings()
        tries = 1 + int(settings["retries"])
        verdict = None
        self.pick_verdict = None
        for n in range(tries):
            if n:
                if cancel.is_set():
                    raise SliceRefused("Stopped. The tool is raised.")
                self._checked(at)
                self._tip_to(at[:2], at[2])
            self.aspirate(settings["volume"], settings["flow"])
            self._rise_out(settings["rise_mm"], settings["rise_speed"])
            if camera is None or self.before_cut is None or regions is None:
                break
            after = self._frame_at(camera, SETTLE_S, CHECK_TIMEOUT_S)
            verdict = check.compare(self.before_cut, after, regions, name)
            log.info("pick-up %d of %d: %s", n + 1, tries, verdict.said)
            if verdict.kind != check.MISSED:
                break
        self.dragged_to = None
        if verdict is not None and verdict.kind == check.MISSED:
            verdict = check.Verdict(check.MISSED,
                                    f"{name} was not taken in after "
                                    f"{tries} tries.")
        self.pick_verdict = verdict
        if verdict is None:
            return self._reached(f"Aspirated {settings['volume']:g} µl.")
        return self._reached(verdict.said if verdict.kind == check.PICKED
                             else None)

    # -- the washing plate (`wash`, SLICE_PLAN §9 steps 9 to 11) -------------

    def wash_settings(self) -> dict:
        state = self.state
        return {"above_mm": state.wash_above_mm,
                "volume": state.wash_volume_ul, "flow": state.wash_flow_ul_s,
                "wait_s": state.wash_wait_s}

    def wash_xy(self) -> tuple[float, float]:
        """The pose that puts the needle's mouth (the corner while it is
        not measured) over the lower camera's middle."""
        if self.lower_map() is None:
            raise SliceRefused("Calibrate the lower camera first.")
        w, h = self.state.lower_map_resolution
        return self.lower_xy(w / 2.0, h / 2.0)

    def lower_xy(self, u: float, v: float) -> tuple[float, float]:
        """The pose that puts the needle's mouth (the corner while it is
        not measured) over pixel (u, v) of the lower camera."""
        pixel_map = self.lower_map()
        if pixel_map is None:
            raise SliceRefused("Calibrate the lower camera first.")
        xy = np.asarray(pixel_map.robot(u, v), dtype=float)
        needle = tool.needle_from_corner(self.state)
        if needle is not None:
            xy = xy - needle
        return float(xy[0]), float(xy[1])

    def wash(self, *, cancel: threading.Event) -> Reached:
        """Over the lower camera's middle, slowing down to `wash_above_mm`
        over the washing plate's bottom: all in the tip out, a wait, the
        volume in again, a wait, out again; then straight up, slowly first.
        The cuboid stays in the washing plate. **Moves the tool down.**"""
        self._need_tip()
        if self.state.in_tip_ul <= 0:
            raise SliceRefused("Pick a cuboid up first.")
        if self.state.lower_camera_slot is None:
            raise SliceRefused("Put the lower camera on the deck first.")
        settings = self.wash_settings()
        xy = self.wash_xy()
        z = self.state.lower_camera_surface_mm + settings["above_mm"]
        self._checked((*xy, z))
        self._tip_to(xy, z)
        try:
            self.dispense(self.state.in_tip_ul, settings["flow"])
            for out in (False, True):
                if cancel.wait(settings["wait_s"]):
                    raise SliceRefused("Stopped. The tool is raised.")
                if out:
                    self.dispense(self.state.in_tip_ul, settings["flow"])
                else:
                    self.aspirate(settings["volume"], settings["flow"])
        finally:
            self.motion.rise(slowly=True)
        return self._reached("Washed. Counting the cuboids…")

    # -- picked up again, into the well (SLICE_PLAN §9 steps 12 to 16) --------

    def repick(self, u: float, v: float, *,
               cancel: threading.Event) -> Reached:
        """Step 13: the needle over pixel (u, v) of the lower camera (a
        cuboid in the washing plate), slowing down to `repick_above_mm` over
        its bottom, the pick-up's volume aspirated, the tool raised slowly.
        **Moves the tool down.**"""
        self._need_tip()
        if self.state.lower_camera_slot is None:
            raise SliceRefused("Put the lower camera on the deck first.")
        xy = self.lower_xy(u, v)
        z = self.state.lower_camera_surface_mm + self.state.repick_above_mm
        self._checked((*xy, z))
        settings = self.pick_settings()
        self._tip_to(xy, z)
        try:
            if cancel.is_set():
                raise SliceRefused("Stopped. The tool is raised.")
            self.aspirate(settings["volume"], settings["flow"])
        finally:
            self.motion.rise(slowly=True)
        return self._reached(f"Aspirated {settings['volume']:g} µl from the "
                             f"washing plate.")

    def deposit(self, slot: int, definition, plate_name: str, cell: str,
                *, cancel: threading.Event) -> Reached:
        """Steps 14 to 16: to the plate's next well as it lies
        (`to_aligned_well`), `deposit_below_rim_mm` under its rim, all in the
        tip out at the pick-up's flow, the tool raised slowly; the well
        filled and the deposit written (`records`). **Moves the tool
        down.**"""
        self._need_tip()
        if self.state.in_tip_ul <= 0:
            raise SliceRefused("The tip is empty.")
        held = self.placement(slot, definition)
        well = held.next_well
        if held.full or well is None:
            raise SliceRefused("The plate is full. Replace it.")
        self.to_aligned_well(slot, definition, well,
                             -self.state.deposit_below_rim_mm)
        try:
            if cancel.is_set():
                raise SliceRefused("Stopped. The tool is raised.")
            self.dispense(self.state.in_tip_ul, self.state.pick_flow_ul_s)
        finally:
            self.motion.rise(slowly=True)
        state = self.state
        overview = state.slice_overview
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = overview.name if overview and overview.name else \
            state.slice_name
        self.last_deposit = records.Deposit(
            time=records.Deposit.now(), slice=name,
            slice_before=overview.before if overview else state.slice_before,
            slice_after=overview.after if overview else state.slice_after,
            cell=cell, slot=int(slot), plate=plate_name, well=well,
            photo=f"well_{slot}_{well}_{name}_{cell}_{stamp}.png")
        records.append(self.last_deposit)
        following = self.well_filled(slot, definition, well)
        return self._reached(f"{cell} into {well}. {following}".strip())

    def _rise_out(self, over_mm: float, speed: float) -> None:
        """Straight up slowly to `over_mm` over the membrane (out of the
        liquid), then to the travel height."""
        x, y, z = (float(v) for v in xyz(self.api))
        membrane = self.state.map_z_mm
        if membrane is not None and z < membrane + over_mm:
            move_to(self.api, (x, y, membrane + over_mm), min_z_height=1.0,
                    force_direct=True, speed=speed)
        self.motion.rise()

    def _checked(self, pose) -> None:
        problem = self.motion.refused(pose)
        if problem:
            raise SliceRefused(problem)

    def return_up(self) -> Reached:
        """Back over where the tip last aspirated."""
        if self.aspirated_at is None:
            raise SliceRefused("Aspirate first.")
        x, y, z = self.aspirated_at
        self._checked((x, y, z + RETURN_ABOVE_MM))
        return Reached(tuple(self._tip_to((x, y), z + RETURN_ABOVE_MM)),
                       "Back over the aspirate point.")

    def to_sample(self) -> Reached:
        sample = self.state.sample
        if sample is None:
            raise SliceRefused("Save a sample position first.")
        self._checked(sample)
        return Reached(tuple(self._tip_to(sample[:2], sample[2])),
                       "At the sample.")

    def save_sample(self) -> Reached:
        pose = self.pose()
        self.state.sample = tuple(float(v) for v in pose)
        self._save()
        return Reached(pose, "Sample position saved.")

    def overview_floor(self) -> float:
        """The lowest the tool's end goes at the overview pose: the dish's
        top and `DISH_CLEARANCE_MM`."""
        return (self.state.microscope_surface_mm + self.state.dish_height_mm
                + DISH_CLEARANCE_MM)

    def dish_center(self) -> tuple[float, float] | None:
        """Where the dish lies: the microscope's picture's middle through
        the map, else its slot's center; None with no microscope placed."""
        state = self.state
        if state.microscope_slot is None:
            return None
        size = state.map_resolution
        pixel_map = (self.pixel_map(state.map_device, size) if size
                     else None)
        return surface.over(state, deck.MICROSCOPE, pixel_map, size)

    def over_the_dish(self, xy) -> bool:
        """Whether the tool at `xy` is over the dish or within
        `DISH_CLEARANCE_MM` of its wall. The upper camera over the dish
        leaves the tool beside it, where it may stand lower (the bench,
        2026-12-28)."""
        center = self.dish_center()
        if center is None:
            return True
        reach = self.state.dish_diameter_mm / 2 + DISH_CLEARANCE_MM
        return math.dist(tuple(xy)[:2], center) <= reach

    def overview_refusal(self, z: float, xy=None) -> str:
        """Why the tool is not to stand at `z` (at `xy`, when given) at the
        overview position, or "". The robot must know the tool is on: else
        its Z is the nozzle's, the tool hanging under it. Over the dish its
        end is kept above the wall; beside it the jog envelope's floors
        hold, as for a jog step."""
        if self.tip.attached is not True:
            return "Tell the robot the tool is on first (Manual tip on)."
        if xy is not None:
            beside = refusal(self.jog_limits(), (*tuple(xy)[:2], z))
            if beside:
                return f"Not reachable: {beside}."
            if not self.over_the_dish(xy):
                return ""
        floor = self.overview_floor()
        if z < floor - 1e-6:
            return (f"Too low over the dish: Z {z:.1f} is under {floor:.1f}, "
                    f"its top and {DISH_CLEARANCE_MM:g} mm.")
        return ""

    def retract(self) -> Reached:
        """The tool straight up where it stands, to the travel height, the
        top the program moves at (`Motion.rise`)."""
        reached = self.motion.rise()
        return Reached(tuple(float(v) for v in reached), "Tool raised.")

    def clear_of_dish(self) -> Reached:
        """The tool straight up out of the dish, slowly first, before the
        dish is moved by hand."""
        reached = self.motion.rise(slowly=True)
        return Reached(tuple(float(v) for v in reached), "Tool raised.")

    def save_overview_pose(self) -> Reached:
        """Where the upper camera sees the whole dish on the microscope
        (`overview`): the pose now, the tool clear of the dish. A new pose
        loses the match."""
        pose = tuple(float(v) for v in self.pose())
        problem = self.overview_refusal(pose[2], pose[:2])
        if problem:
            raise SliceRefused(problem)
        old = self.state.overview_pose
        if old is not None and max(abs(a - b) for a, b in zip(old, pose))                 > OVERVIEW_AT_MM:
            self.state.overview_match = None
        self.state.overview_pose = pose
        self._save()
        return Reached(pose, "Overview position saved.")

    def to_overview_pose(self) -> Reached:
        """The overview position saved; before one is, its default: the
        calibration's X and Y (the microscope map's middle, `dish_center`)
        at the travel height, the top, for the camera to be brought over the
        dish by hand and the position saved."""
        pose = self.state.overview_pose
        if pose is None:
            xy = self.dish_center()
            if xy is None:
                raise SliceRefused("Put the microscope on the deck first.")
            if self.tip.attached is not True:
                raise SliceRefused(
                    "Tell the robot the tool is on first (Manual tip on).")
            reached = self.motion.tip_to(tuple(xy), float("inf"))
            return Reached(tuple(float(v) for v in reached),
                           "At the calibration's X Y, at the top. Move the "
                           "camera over the dish, then Save position.")
        problem = self.overview_refusal(pose[2], pose[:2])
        if problem:
            raise SliceRefused(problem)
        self._checked(pose)
        return Reached(tuple(self._tip_to(pose[:2], pose[2])),
                       "At the overview position.")

    def _to_well_top(self, labware_id: str, definition, well: str,
                     offset) -> None:
        """Over a well, `offset` from its top: across at the travel height
        to over it as the drawing has it, then the robot's own move to the
        well straight down (it knows the platform under it) to
        `approach.FAR_MM` higher, then down the rest slowing (`_down_to`).
        Never the robot's arc: with the tool's length it goes out of
        bounds in Z (FailedToPlanMoveError, on the bench)."""
        entry = next((e for e in self.labware.values()
                      if e.labware_id == labware_id), None)
        if entry is None:
            raise SliceRefused("The robot session does not hold this plate. "
                               "Put it on the deck again.")
        x, y, z = (float(v) for v in offset)
        over = plate.nominal(definition, int(entry.slot), well) + (x, y)
        self.motion.tip_to(tuple(over), float("inf"))
        require_ok(self.api.move_to_well(
            labware_id, well, well_location="top",
            offset=(x, y, z + approach.FAR_MM), force_direct=True,
            verbose=False), "move to well")
        self._down_to(float(self.pose()[2]) - approach.FAR_MM)

    # -- a plate as put down (`plate`) -----------------------------------------

    def placement(self, slot: int, definition) -> Placement:
        """The plate in `slot` as put down; a new one, starting at its
        first well, for a plate not seen there."""
        held = self.state.placements.get(str(slot))
        if held is None or held.load_name != definition.load_name:
            held = Placement(load_name=definition.load_name,
                             next_well=definition.wells[0])
            self.state.placements[str(slot)] = held
        return held

    def plate_fit(self, slot: int, definition) -> plate.Fit | None:
        held = self.state.placements.get(str(slot))
        if (held is None or held.load_name != definition.load_name
                or held.turn_deg is None):
            return None
        return plate.Fit(held.turn_deg, held.shift, held.rim_z,
                         held.spacing_error_mm)

    def to_corner(self, labware_id: str, definition, which: int,
                  offset) -> Reached:
        """The tool over the plate's first (0) or last (1) well as the
        drawing has it, `plate.APPROACH_MM` over its top, the well offset's
        x and y added: near enough to center by hand."""
        well = plate.corners(definition)[which]
        self._to_well_top(labware_id, definition, well,
                          (float(offset[0]), float(offset[1]),
                           plate.APPROACH_MM))
        return self._reached(f"Over {well}. Center the holder over it.")

    def mark_corner(self, slot: int, definition, which: int) -> Reached:
        """The pose now as the holder centered over the first (0) or last
        (1) well; with both, the plate's shift and turn. Two that do not
        agree with the drawing are refused, the second forgotten."""
        pose = self.pose()
        held = self.placement(slot, definition)
        well = plate.corners(definition)[which]
        if which == 0:
            held.first_pose = tuple(float(v) for v in pose)
            # The holder's offset from the axis, as centered by hand: what
            # Tool to A1 adds next time, no axis measured for it.
            first = plate.nominal(definition, slot, well)
            offset = list(self.state.well_offset)
            offset[0] = float(pose[0] - first[0])
            offset[1] = float(pose[1] - first[1])
            self.state.well_offset = tuple(offset)
        else:
            held.last_pose = tuple(float(v) for v in pose)
        held.turn_deg = held.shift = held.rim_z = None
        held.spacing_error_mm = held.measured_at = None
        said = f"{well} centered."
        if held.first_pose is not None and held.last_pose is not None:
            first, last = plate.corners(definition)
            try:
                found = plate.fit(plate.nominal(definition, slot, first),
                                  held.first_pose,
                                  plate.nominal(definition, slot, last),
                                  held.last_pose)
            except ValueError as exc:
                if which == 0:
                    held.first_pose = None
                else:
                    held.last_pose = None
                self._save()
                raise SliceRefused(str(exc)) from exc
            held.turn_deg = found.turn_deg
            held.shift = tuple(float(v) for v in found.shift)
            held.rim_z = found.rim_z
            held.spacing_error_mm = found.spacing_error_mm
            held.measured_at = datetime.now(timezone.utc)
            said = f"Plate aligned: turned {found.turn_deg:+.2f}°."
        self._save()
        return Reached(tuple(pose), said)

    def to_aligned_well(self, slot: int, definition, well: str,
                        above_rim_mm: float) -> Reached:
        """The holder over `well`'s middle, as the plate lies, at
        `above_rim_mm` over the height its corners were centered at."""
        found = self.plate_fit(slot, definition)
        if found is None:
            raise SliceRefused("Align the plate first.")
        held = self.placement(slot, definition)
        if held.full:
            raise SliceRefused("The plate is full. Replace it.")
        xy = plate.target(found, plate.nominal(definition, slot, well))
        z = found.rim_z + float(above_rim_mm)
        self._checked((*xy, z))
        return Reached(tuple(self._tip_to(tuple(xy), z)),
                       f"Over {well}.")

    def mark_upper_offset(self, slot: int, definition,
                          well: str = "A1") -> Reached:
        """The pose now as the upper camera's crosshair on `well` of the
        plate as it lies: where the upper camera looks from the holder. Moves
        nothing."""
        found = self.plate_fit(slot, definition)
        if found is None:
            raise SliceRefused("Align the plate first.")
        pose = self.pose()
        under = plate.target(found, plate.nominal(definition, slot, well))
        offset = (float(pose[0] - under[0]), float(pose[1] - under[1]))
        self.state.upper_offset_mm = offset
        self.state.upper_offset_at = datetime.now(timezone.utc)
        self._save()
        return Reached(tuple(pose), "Upper camera offset saved: X "
                       f"{offset[0]:+.2f}, Y {offset[1]:+.2f} mm.")

    def to_photo(self, slot: int, definition, well: str) -> Reached:
        """The upper camera over `well` of the plate as it lies, at the
        travel height (`upper_offset_mm`)."""
        found = self.plate_fit(slot, definition)
        offset = self.state.upper_offset_mm
        if found is None or offset is None:
            raise SliceRefused("Save the upper camera's offset first.")
        under = plate.target(found, plate.nominal(definition, slot, well))
        xy = (float(under[0] + offset[0]), float(under[1] + offset[1]))
        travel = self.motion.travel_z
        self._checked((*xy, travel if travel is not None
                       else self.pose()[2]))
        return Reached(tuple(self.motion.camera_to(xy)),
                       f"Upper camera over {well}.")

    def replace_plate(self, slot: int, definition, next_well: str) -> None:
        """The plate in `slot` put down again: its alignment forgotten, the
        filling to go on from `next_well`. Moves nothing."""
        if next_well not in definition.wells:
            raise SliceRefused(f"{next_well} is not a well of this plate.")
        self.state.placements[str(slot)] = Placement(
            load_name=definition.load_name, next_well=next_well)
        self._save()

    def start_from(self, slot: int, definition, well: str) -> None:
        """The next cuboid into `well`, the alignment kept. Moves nothing."""
        if well not in definition.wells:
            raise SliceRefused(f"{well} is not a well of this plate.")
        held = self.placement(slot, definition)
        held.next_well = well
        held.full = False
        self._save()

    def well_filled(self, slot: int, definition, well: str) -> str:
        """`well` filled: the next one is the well after it. Returns what
        is said, the plate full after its last well."""
        held = self.placement(slot, definition)
        if held.next_well != well:
            return ""
        held.next_well = plate.following(definition, well)
        held.full = held.next_well is None
        self._save()
        return ("The plate is full. Replace it." if held.full
                else f"Next well: {held.next_well}.")

    # -- the microscope ------------------------------------------------------

    def pixel_map(self, device: str | None,
                  size) -> PixelToRobot | None:
        """The stored map, if it is of this device in this mode and still
        looks like one."""
        state = self.state
        if (state.matrix is None or device != state.map_device
                or tuple(size) != tuple(state.map_resolution or ())):
            return None
        pixel_map = PixelToRobot(tuple(map(tuple, state.matrix)))
        problem = calibration.check(pixel_map)
        if problem:
            log.error("the stored map is not used: %s", problem)
            return None
        return pixel_map

    def lower_map(self) -> PixelToRobot | None:
        """The lower camera's map, if it is of the lower camera's device
        and still looks like one."""
        state = self.state
        if (state.lower_matrix is None or state.lower_map_resolution is None
                or state.lower_map_device != state.lower_device):
            return None
        pixel_map = PixelToRobot(tuple(map(tuple, state.lower_matrix)))
        problem = calibration.check(pixel_map)
        if problem:
            log.error("the lower camera's map is not used: %s", problem)
            return None
        return pixel_map

    def to_pixel(self, device: str, size, u: float, v: float) -> Reached:
        """The tool's point to pixel (u, v), straight across at its height."""
        pixel_map = self.pixel_map(device, size)
        if pixel_map is None:
            raise SliceRefused("Calibrate first.")
        pose = self.pose()
        target = pixel_map.robot(u, v)
        problem = (calibration.click_refusal(pixel_map, pose[:2], target, size)
                   or self.motion.refused((*target, pose[2])))
        if problem:
            raise SliceRefused(problem)
        return Reached(tuple(self.motion.slide_to(target)))

    def _corner_at(self, camera, settle_s: float = SETTLE_S):
        time.sleep(settle_s)
        frame = camera.read_after(time.monotonic(), skip=FRAMES_AFTER_SETTLING)
        return calibration.find_corner(frame)

    def _why_lost(self, camera, where: str, reached) -> None:
        """Why the corner was not found, into the log, and the picture
        saved beside the log, for a calibration that lost the blade."""
        try:
            frame = camera.read_after(time.monotonic(),
                                      skip=FRAMES_AFTER_SETTLING)
            why = corner_module.corner_refusal(frame)
            log.error("calibrate: blade lost at %s, robot (%.3f, %.3f): %s",
                      where, reached[0], reached[1], why or "found again")
            self._save_picture(frame, f"blade-lost-{where.replace(' ', '')}")
        except Exception as exc:                     # noqa: BLE001
            log.warning("calibrate: why the blade was lost: %s", exc)

    def _save_picture(self, frame, tag: str) -> None:
        """`frame` beside the log, named by `tag` and the time, for a
        measurement that did not find what it looked for. Not in the mock."""
        if self.mock or frame is None:
            return
        try:
            import cv2

            from .. import paths
            target = (paths.logs_dir()
                      / f"{tag}-{datetime.now():%Y%m%d-%H%M%S}.png")
            cv2.imwrite(str(target), frame)
            log.error("the picture is %s", target)
        except Exception as exc:                     # noqa: BLE001
            log.warning("the picture was not saved: %s", exc)

    def focus(self, camera, *, cancel: threading.Event) -> Reached:
        """The tool to the height where the blade is sharpest: down through
        `focus.RANGE_MM` either side of where it stands, from the top, each
        frame scored about the corner, then to the best. See `focus`. Back
        where it started if stopped or failed."""
        start = np.array(self.pose())
        corner = self._corner_at(camera, settle_s=0.0)
        if corner is None:
            raise CalibrationRefused("The blade is not in the picture.")
        self._in_the_middle(corner, camera)
        done = False
        try:
            best, reached = self._sweep(
                camera, lambda frame: focus.blade_sharpness(frame, corner),
                float(start[2]), start, "blade", cancel)
            done = True
        finally:
            if not done:
                self._back_to(start)
        return Reached(tuple(reached), f"Sharpest at Z {best:.2f}.")

    def _sweep(self, camera, score, around_z: float, start, what: str,
               cancel: threading.Event):
        """Down through `focus.heights(around_z)`, each frame scored by
        `score`, then to the sharpest from above. Returns it and the pose
        reached. Refused past `limits` from `start` or with the sharpest at
        an end; the caller takes the tool back."""
        zs = focus.heights(around_z)
        problem = limits.too_far(start, (*start[:2], zs[-1]))
        if problem:
            raise limits.NeedsHand(problem)
        problem = next(filter(None, (self.motion.refused((*start[:2], z))
                                     for z in (zs[0], zs[-1]))), "")
        if problem:
            raise CalibrationRefused(problem)
        scores = []
        for z in zs:
            if cancel.is_set():
                raise CalibrationRefused("Stopped. The tool is back.")
            self._to_height(z)
            frame = self._frame_at(camera, FOCUS_SETTLE_S)
            scores.append(score(frame))
        best, inside = focus.best_height(zs, scores)
        log.info("focus on the %s: %s", what, ", ".join(
            f"{z:.2f} {s:.0f}" for z, s in zip(zs, scores)))
        if not inside:
            raise limits.NeedsHand(
                f"The {what} is sharpest past the {focus.RANGE_MM:g} mm "
                f"looked at, near Z {best:.2f}. The tool is back: bring it "
                f"near the focus by hand, then try again.")
        # From above, as the steps came.
        self._to_height(best + focus.STEP_MM)
        return best, self._to_height(best)

    def _back_to(self, start) -> None:
        try:
            self._to_height(float(start[2]))
        except Exception as exc:                 # noqa: BLE001
            log.warning("could not go back to the start: %s", exc)

    # -- the tool (`tool`, SLICE_PLAN §9 step 3b) -----------------------------

    def _current_map(self, device: str, size):
        pixel_map = self.pixel_map(device, size)
        if pixel_map is None:
            raise CalibrationRefused("Calibrate first.")
        return pixel_map

    def measure_axis(self, camera, device: str, *,
                     cancel: threading.Event) -> Reached:
        """With no tool on, the nozzle's hole: found in the middle of the
        picture, focused, its pixel and the pose kept. The lens's scale is
        the map's, so a calibration comes first; the axis then holds for
        every mounting, as long as the microscope stands where it does."""
        if self.tip.attached is not False:
            raise CalibrationRefused("Take the tool off first: the nozzle's "
                                     "end is what is looked for.")
        pixel_map = self._current_map(device, camera.resolution)
        frame = self._frame_at(camera, 0.0)
        hole = tool.find_nozzle(frame, pixel_map.mm_per_px)
        if hole is None:
            raise CalibrationRefused("The nozzle is not in the picture.")
        problem = limits.off_middle(hole.center, camera.resolution, "nozzle")
        if problem:
            raise limits.NeedsHand(problem)
        start = np.array(self.pose())
        done = False
        try:
            _best, reached = self._sweep(
                camera, lambda frame: focus.sharpness(frame, hole.center),
                float(start[2]), start, "nozzle", cancel)
            seen = tool.find_nozzle(self._frame_at(camera, FOCUS_SETTLE_S),
                                    pixel_map.mm_per_px, near=hole.center)
            if seen is None:
                raise CalibrationRefused("The nozzle was lost once focused. "
                                         "Nothing was saved.")
            done = True
        finally:
            if not done:
                self._back_to(start)
        state = self.state
        state.axis_pixel = seen.center
        state.axis_pose = tuple(float(v) for v in reached)
        state.axis_device = device
        state.axis_resolution = tuple(camera.resolution)
        state.axis_measured_at = datetime.now(timezone.utc)
        self._save()
        log.info("axis: pixel (%.1f, %.1f) at (%.3f, %.3f, %.3f), hole "
                 "%.2f mm", *seen.center, *reached, seen.diameter_mm)
        return Reached(tuple(reached), "Axis measured and saved.")

    def measure_needle(self, camera, device: str, *,
                       cancel: threading.Event) -> Reached:
        """The needle's mouth, lowered into the map's plane and focused
        there, from the corner in the L's axes; back where it started. For
        this mounting: done after each calibration."""
        if not self.tip.attached:
            raise CalibrationRefused("Put the tool on first.")
        pixel_map = self._current_map(device, camera.resolution)
        state = self.state
        if state.blade_across_px is None:
            raise CalibrationRefused("Calibrate first.")
        start = np.array(self.pose())
        # Looked for where the tool stands, the blade in focus, and only
        # then NEEDLE_ABOVE_BLADE_MM lower; the focus looked for about the
        # height it was found at. On the bench the mouth was sharp enough
        # at the blade's height (2026-12-28), how far up it is not known.
        lowered = float(start[2]) - tool.NEEDLE_ABOVE_BLADE_MM
        try:
            around = float(start[2])
            frame = self._frame_at(camera, 0.0)
            mouth = tool.find_mouth(frame, pixel_map.mm_per_px)
            if mouth is None:
                self._save_picture(frame, "needle-lost-at-blade")
                problem = (limits.too_far(start, (*start[:2], lowered))
                           or self.motion.refused((*start[:2], lowered)))
                if problem:
                    raise CalibrationRefused(problem)
                self._to_height(lowered)
                around = lowered
                frame = self._frame_at(camera, FOCUS_SETTLE_S)
                mouth = tool.find_mouth(frame, pixel_map.mm_per_px)
            if mouth is None:
                log.error("needle: no mouth found at Z %.2f nor %.2f",
                          start[2], lowered)
                self._save_picture(frame, "needle-lost-lower")
                raise CalibrationRefused(
                    "The needle's mouth is not in the picture. The tool is "
                    "back.")
            log.info("needle: mouth at (%.0f, %.0f), %.2f mm, at Z %.2f",
                     *mouth.center, mouth.diameter_mm, around)
            problem = limits.off_middle(mouth.center, camera.resolution,
                                        "needle")
            if problem:
                raise limits.NeedsHand(problem)
            _best, reached = self._sweep(
                camera, lambda frame: focus.sharpness(frame, mouth.center),
                around, start, "needle", cancel)
            seen = tool.find_mouth(self._frame_at(camera, FOCUS_SETTLE_S),
                                   pixel_map.mm_per_px, near=mouth.center)
            if seen is None:
                raise CalibrationRefused("The needle's mouth was lost once "
                                         "focused. Nothing was saved.")
        finally:
            self._back_to(start)
        offset = pixel_map.robot(*seen.center) - np.asarray(reached[:2])
        axes = tool.blade_axes(state.matrix, state.blade_across_px,
                               state.blade_up_px)
        in_l = tool.in_l(offset, axes)
        said = "Needle measured and saved."
        before = state.needle_in_l_mm
        if before is not None:
            moved = float(np.hypot(in_l[0] - before[0], in_l[1] - before[1]))
            if moved > tool.NEEDLE_CHANGE_MM:
                said = (f"Needle measured and saved. It moved {moved:.2f} mm "
                        f"on the tool since last time.")
        state.needle_in_l_mm = in_l
        state.needle_map_at = state.map_measured_at
        self._save()
        log.info("needle: (%.3f, %.3f) mm in the L's axes, mouth %.2f mm",
                 *in_l, seen.diameter_mm)
        return Reached(tuple(self.pose()), said)

    def set_holder(self, along_mm: float, across_mm: float,
                   radius_mm: float) -> None:
        """The holder's middle in the L's axes and its radius, as measured
        with a measuring microscope."""
        if radius_mm <= 0:
            raise SliceRefused("The radius has to be more than 0.")
        self.state.holder_in_l_mm = (float(along_mm), float(across_mm))
        self.state.holder_radius_mm = float(radius_mm)
        self._save()

    @staticmethod
    def _in_the_middle(corner, camera) -> None:
        """An automatic measurement starts with the blade in the middle of
        the picture (`limits`)."""
        problem = limits.off_middle(corner.point, camera.resolution)
        if problem:
            raise limits.NeedsHand(problem)

    def _frame_at(self, camera, settle_s: float, timeout: float = 2.0):
        time.sleep(settle_s)
        return camera.read_after(time.monotonic(), skip=FRAMES_AFTER_SETTLING,
                                 timeout=timeout)

    def calibrate(self, camera, device: str, spacing_mm: float, *,
                  cancel: threading.Event,
                  which: str = "microscope") -> Reached:
        """The tool round four points about where it stands, at its height,
        and the map from what was seen. See `calibration`. It ends back at
        the start, however it ends. Stores nothing unless all of it passes.
        `which` "lower": the lower camera's map, at the washing plate's
        bottom; the blades and the membrane are the microscope's."""
        start = np.array(self.pose())
        corner = self._corner_at(camera, settle_s=0.0)
        if corner is None:
            raise CalibrationRefused("The blade is not in the picture.")
        self._in_the_middle(corner, camera)
        current = (self.lower_map() if which == "lower"
                   else self.pixel_map(device, camera.resolution))
        scale = (current.mm_per_px if current
                 else calibration.NOMINAL_MM_PER_PX)
        problem = calibration.room_refusal(corner.point, camera.resolution,
                                           spacing_mm, scale)
        targets = [start[:2] + offset
                   for offset in calibration.offsets(spacing_mm)]
        far = next(filter(None, (limits.too_far(start, (*xy, start[2]))
                                 for xy in targets)), "")
        if far:
            raise limits.NeedsHand(far)
        problem = problem or next(
            filter(None, (self.motion.refused((*xy, start[2]))
                          for xy in targets)), "")
        if problem:
            raise CalibrationRefused(problem)

        pairs = []
        try:
            for number, xy in enumerate(targets, start=1):
                if cancel.is_set():
                    raise CalibrationRefused("Stopped. Nothing was saved.")
                reached = self.motion.slide_to(xy)
                seen = self._corner_at(camera)
                if seen is None:
                    self._why_lost(camera, f"point {number}", reached)
                    raise CalibrationRefused(
                        f"The blade was lost at point {number}. Nothing was "
                        f"saved.")
                log.info("point %d: robot (%.3f, %.3f), pixel (%.1f, %.1f), "
                         "tilt %.2f°", number, reached[0], reached[1],
                         *seen.point, seen.tilt_deg)
                pairs.append((tuple(reached[:2]), seen.point))
        finally:
            try:
                self.motion.slide_to(start[:2])
            except Exception as exc:                 # noqa: BLE001
                log.warning("could not go back to the start: %s", exc)

        pixel_map, residual = calibration.judge(pairs)
        back = self._corner_at(camera)
        if back is None:
            raise CalibrationRefused("The blade was lost back at the start. "
                                     "Nothing was saved.")
        pose = self.pose()
        gap = calibration.verify(pixel_map, pose[:2], back.point)

        state = self.state
        if which == "lower":
            state.lower_matrix = [list(row) for row in pixel_map.matrix]
            state.lower_map_device = device
            state.lower_map_resolution = tuple(camera.resolution)
            state.lower_map_measured_at = datetime.now(timezone.utc)
            state.lower_map_z_mm = float(start[2])
            self._save()
            log.info("lower camera calibrated: %.2f µm per pixel, fit %.3f "
                     "mm, back at the start %.3f mm",
                     pixel_map.mm_per_px * 1000, residual, gap)
            return Reached(pose, "Lower camera calibrated and saved.")
        state.matrix = [list(row) for row in pixel_map.matrix]
        state.map_device = device
        state.map_resolution = tuple(camera.resolution)
        state.map_measured_at = datetime.now(timezone.utc)
        state.map_z_mm = float(start[2])
        said = "Calibrated and saved."
        if back.across_out is not None:
            if (state.blade_angle_deg is not None and abs(
                    back.angle_deg - state.blade_angle_deg) > BLADE_TURN_DEG):
                said = (f"Calibrated and saved. The blades are "
                        f"{back.angle_deg:.1f}° apart, "
                        f"{state.blade_angle_deg:.1f}° last time: check the "
                        f"tool.")
            off_square = abs(back.angle_deg - 90.0)
            if off_square > state.blade_square_tol_deg:
                said += (f" The blades are {off_square:.1f}° from square: "
                         f"check the holder.")
            state.blade_across_px = back.across_out
            state.blade_up_px = back.up_out
            state.blade_angle_deg = back.angle_deg
        self._save()
        log.info("calibrated: %.2f µm per pixel, fit %.3f mm, back at the "
                 "start %.3f mm, blades %.2f° apart", pixel_map.mm_per_px * 1000,
                 residual, gap, back.angle_deg)
        return Reached(pose, said)

    def jog_limits(self):
        """The jog envelope (`Motion.envelope`) with a floor over each
        device on the deck, under its surface (`surface.floors`). Only a jog
        step's: the program's own moves go by their own heights."""
        limits = self.motion.envelope
        return replace(limits, floors=(*limits.floors,
                                       *surface.floors(self.state)))

    def _save(self) -> None:
        with self._lock:
            save_state(self.state)
        # A device placed or a surface typed or touched moves its floor.
        if self.jog is not None:
            self.jog.limits = self.jog_limits()

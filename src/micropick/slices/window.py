"""Slice picking's one window: a camera's picture and a column of cards.

The picture is one of three cameras (`cameras`), switched by the buttons
over it, only the one shown open. One job at a time: `_run` claims the
robot's lease, and a claim refused is said, never queued. A left click on
the microscope's picture sends the tool there through `Rig.to_pixel`; on
the upper or lower camera's a click moves nothing. A right click goes to the
saved sample position. The keys are the
main program's (`gui.keys`, as bound in Settings) and this page's own
(`OWN_KEYS`), and none works while a field has the keyboard. Esc is Stop: the
first asks the job to stop at its next safe point, a second within 10 s holds
the robot (`OpentronsAPI.hold`) until the job has ended.

A worker's `finished` is connected to a bound method, never a lambda: a lambda
has no receiver, so Qt runs it on the worker's thread, and a widget touched
there takes the program down (`gui.workers.base`).
"""

from __future__ import annotations

import logging
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QDoubleValidator, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup,
                               QSlider,
                               QDialog, QDialogButtonBox, QFileDialog,
                               QGridLayout, QHBoxLayout, QInputDialog,
                               QComboBox, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem,
                               QMainWindow, QMessageBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import paths
from ..config.labware import LabwareError
from ..gui import keys as key_actions
from ..gui.labware_kinds import catalogue, facts, kind
from ..gui.theme import COLORS, SPACING
from ..gui.theme.icons import icon
from ..gui.theme.factory import (Section, card, danger_button, heading,
                                 labeled,
                                 muted_label, number_field, primary_button,
                                 reserve, scroll_column, secondary_button,
                                 select)
from ..gui.widgets.banner import Banner
from ..gui.widgets.camera_view import CameraView
from ..gui.widgets.controls import Switch
from ..gui.widgets.feed_row import FeedRow
from ..gui.widgets.footer import Footer
from ..gui.widgets.jog_pad import JogPad, step_chip_text, step_ink
from ..gui.widgets.jog_panel import TYPING_HELP
from ..gui.widgets.mini_deck import DeckTile
from ..gui.widgets.slot_chooser import SlotChooser
from ..gui.widgets.step_bar import StepBar
from ..gui.widgets.tip_gauge import TipGauge
from ..gui.widgets.toast import show_toast
from ..gui.widgets.well_picker import WellPicker
from ..gui.workers import Worker
from ..hardware import devices
from ..viz import overlays
from ..workflows.jog import Reached
from . import (address, calibration, cameras, check, drag, manual_tip, plate,
               recheck, steps, surface, tool, wash)
from .corner import Corner, find_corner
from .match_dialog import MatchDialog
from .grid import BENCH_MM_PER_PX, PITCHES_MM, Grid, GridNotFound, find_grid
from .overview import (OVERLAP_SEARCH_MM, TURNED_DEG, UNSURE_CELLS,
                       UPPER_AT_SLICE_MM_PER_PX, Dish, Lattice, Moved,
                       NotFound,
                       Registration, find_dish, grid_turn, match_overlap,
                       micro_shift, pick_area, register, register_in,
                       upper_shift)
from .rig import OVERVIEW_AT_MM
from .store import OverviewMatch, SliceOverview, default_slice_name
from .limits import NeedsHand
from . import deck as slice_deck
from .cameras import NAMES, ROLES
from .mock import DEVICES as MOCK_DEVICES
from .mock import OVERVIEW_MIRRORED as MOCK_MIRRORED
from .mock import UPPER_MM_PER_PX as MOCK_UPPER_MM_PER_PX
from .mock import open_mock_camera
from .rig import RESOLUTION, Rig, SliceRefused
from . import picking
from .steps import (ASIDE, MANUAL, OPTIONAL, SETUP, STAGES, STEPS, TITLES,
                    Facts, stage_of)

__all__ = ["SliceWindow"]

log = logging.getLogger(__name__)

SIDE_WIDTH = 440
LOOK_MS = 3000
# What a stop says: the robot session is gone with it (`Rig.stop_now`).
STOPPED = ("Stopped. The robot session ended: Home to go on, then Manual tip "
           "on.")
STOP_NOT_TAKEN = "The robot did not take the stop. Switch it off."
FREQUENT = ("opentrons_96_tiprack_300ul", "corning_96_wellplate_360ul_flat",
            "corning_24_wellplate_3.4ml_flat",
            "corning_384_wellplate_112ul_flat", "vwr_96_tiprack_200ul_xl")
DEFAULT_FOLDER = "slices"
# The Surface card's button at each stage (`surface.STAGES`): the first
# lowering only comes close, the next touch, the last is saved.
TOUCH_WORDS = ("It is close", "It touches", "Save surface")
# The pages whose footer says a job is running (`_show_busy`).
BUSY_SHOWN = ("connect", "tip")
OWN_KEYS = (("B", "Blow out", "_blow_out"),
            ("R", "Return over the aspirate point", "_return"),
            ("G", "Tip go to well", "_go_to_well"),
            ("S", "Save frame", "_save_frame"))
# Picking with the surfaces as typed (`surface.floors`).
# A command the robot did not finish in `rig.ROBOT_TIMEOUT_S`: it may still
# be doing it, and its session not take another.
ROBOT_SLOW = ("The robot did not finish in time. If it stays stuck, Home "
              "starts a new robot session.")
HEIGHTS_WORDS = "Heights not measured. A jog stops 2 mm under the typed surfaces."
HEIGHTS_ASK = ("The microscope's and the lower camera's surfaces are as typed, "
               "not measured. Cut anyway?")
# Only the wheel works on the picture (the operator, 2026-12-29): a click,
# a right click, a double click and a middle drag do nothing. Their code
# stays (`_picture_clicked`, `_double_clicked`), not bound.
MOUSE_HELP = ("Wheel   zoom",)
# Under a device's name in a slot's list: what its slot is for.
DEVICE_USES = {"microscope": "The slice, under the microscope",
               "lower_camera": "The washing plate, over the lower camera"}
HEIGHT_SPAN = (0.0, 150.0)
# The holder's middle in the L's axes, as typed.
HOLDER_SPAN = (-20.0, 20.0)
# Aligning the blade by hand: how often the picture is looked at, the long
# cross at the middle and the blade found, in colors of their own (BGR), and
# how near the middle the corner counts as on it.
ALIGN_MS = 250
# Show grid angle looks for the cuts on the live microscope this often, one
# look at a time (a second or so each at 1600 x 1200).
GRID_ANGLE_MS = 1000
# The blade's two directions drawn through the picture's middle.
BLADE_LINE_COLOR = (255, 0, 255)
# A Dispense this near where Tip go to well left the tool fills that well.
AT_WELL_MM = 0.5
# Left on, it turns itself off after this: it looks at every frame.
ALIGN_LIMIT_MS = 5 * 60 * 1000
ALIGN_OFF_WORDS = ("Align the blade was on for 5 minutes and is now off. "
                   "Turn it on again to go on.")
CROSS_COLOR = (0, 215, 255)          # amber
BLADE_COLOR = (255, 0, 255)          # magenta
ON_THE_MIDDLE_PX = 3


# The grid found on a slice, in a color of its own (BGR): cyan.
GRID_COLOR = (255, 255, 0)
# A corner angle the picture gives this far from the one set is offered.
OFFER_DEG = 0.3
# Moving the dish (Move dish): how often the cuts' angle is looked at while
# it is moved, the grid before the move (amber) and the picked middle (gray),
# and how long a camera is given once open before it is read.
MOVE_LOOK_MS = 3000
BEFORE_COLOR = (0, 215, 255)
PICK_COLOR = (190, 190, 190)
SETTLE_MS = 1000
# The lower camera's calibration points this far apart, mm: it sees more
# of the deck a pixel than the microscope.
LOWER_SPACING_MM = 1.0
# The cuboid picked next, drawn over the grid (BGR): orange.
TARGET_COLOR = (0, 140, 255)
# Back from Manual: the picture this far from the one before, or not found
# in it, and the dish is calibrated again before picking goes on.
MANUAL_MOVED_PX = 2.0
MOVE_STEPS = (("The tool is raised. Move the dish, keeping the cuts along "
               "the drawn grid."),
              "The upper camera measures the shift.",
              "The microscope finds the grid and its names.")


def _row_col(name: str) -> tuple[str, str]:
    """"R3C-1" -> ("3", "-1")."""
    row, col = name[1:].split("C")
    return row, col


def grid_marks(found: Grid | None, names: dict | None = None,
               color=GRID_COLOR) -> list:
    """Each cell's outline, and the rows' and columns' numbers beside the
    first column's and over the first row's: the grid's own, or the
    slice's (`names`, a cell's name to its name on the lattice)."""
    if found is None:
        return []
    names = names or {}
    marks = []
    for cell in found.cells:
        row, col = _row_col(names.get(cell.name, cell.name))
        marks.append(overlays.Polyline(
            points=np.rint(cell.corners).astype(np.int32), closed=True,
            color=color, thickness=1))
        u, v = cell.center
        if cell.col == 1:
            marks.append(overlays.Text(text=row,
                                       org=(round(u) - 12, round(v) + 8),
                                       color=color, scale=0.8))
        if cell.row == 1:
            marks.append(overlays.Text(text=col,
                                       org=(round(u) - 12, round(v) - 24),
                                       color=color, scale=0.8))
    return marks


def grid_words(found: Grid | GridNotFound | None) -> str:
    """What the last look found: "12 × 15 cuboids · 0.40 × 0.39 mm · rows
    at +2.0°", or why none."""
    if found is None:
        return ""
    if isinstance(found, GridNotFound):
        return str(found)
    rows, cols = found.shape
    if not rows:
        return "Cuts found, but no whole cuboid in the picture."
    across, down = found.pitch_mm
    words = (f"{rows} × {cols} cuboids · {across:.2f} × {down:.2f} mm · "
             f"rows at {found.rows.angle_deg:+.1f}°")
    measured = found.measured_deg
    if measured is not None and abs(measured - found.corner_deg) >= OFFER_DEG:
        words += f" · corners {measured:.1f}°"
    return words


# The overview's marks (BGR): the microscope's field (no rim: the bench's
# upper camera does not see all of it).
FIELD_COLOR = (0, 215, 255)


def registration_of(match: OverviewMatch) -> Registration:
    return Registration(matrix=tuple(map(tuple, match.matrix)),
                        scale=match.scale, turn_deg=match.turn_deg,
                        mirrored=match.mirrored, score=match.score,
                        micro_size=tuple(match.micro_size))


def lattice_of(held: SliceOverview) -> Lattice | None:
    if held.lattice is None:
        return None
    origin, col_step, row_step = held.lattice
    return Lattice(origin=tuple(origin), col_step=tuple(col_step),
                   row_step=tuple(row_step))


# The order the surfaces are touched in, left to right on the Surface card:
# the lower camera first, then the microscope (the operator, 2026-12-28).
SURFACE_ORDER = (slice_deck.LOWER_CAMERA, slice_deck.MICROSCOPE)


# The camera a step's page shows as it opens (the operator, 2026-12-28): the
# Tip's the microscope, Slice's the upper camera; Heights' that of the surface
# chosen (`SURFACE_CAMERA`). The buttons over the picture switch it after.
STEP_CAMERA = {"tip": "microscope", "slice": "upper"}
SURFACE_CAMERA = {slice_deck.LOWER_CAMERA: "lower",
                  slice_deck.MICROSCOPE: "microscope"}


# How far the microscope's picture before a move is looked for in the one
# after when no rim gives the shift roughly: the dish moved by hand less.
OVERLAP_WIDE_MM = 1.5
# The overview over the live upper picture, at first (Show overview).
OVERVIEW_OPACITY = 50


def whole(widget: QWidget) -> QWidget:
    """`widget` never narrower than its words."""
    widget.setMinimumWidth(widget.sizeHint().width())
    return widget


class Blended:
    """The view's camera while the first overview is shown over the live
    upper picture: each frame read with the overview laid over it at
    `opacity` (0 to 1), for the dish to be put back by hand where it was.
    Only the view reads it: a measurement reads the camera itself."""

    def __init__(self, camera, overview: np.ndarray, opacity: float):
        self._camera = camera
        self.overview = overview
        self.opacity = float(opacity)

    def read(self):
        ok, frame = self._camera.read()
        if not ok or frame is None or frame.shape != self.overview.shape:
            return ok, frame
        return ok, cv2.addWeighted(self.overview, self.opacity, frame,
                                   1.0 - self.opacity, 0.0)

    def __getattr__(self, name):
        return getattr(self._camera, name)


def next_name(name: str, today: datetime | None = None) -> str:
    """"S12" -> "S13": the number at its end one more, else "-2" added; a
    date at its start ("20261228_T1_S1") made today's."""
    if len(name) > 8 and name[:8].isdigit() and name[8] == "_":
        name = f"{(today or datetime.now()):%Y%m%d}{name[8:]}"
    head = name.rstrip("0123456789")
    digits = name[len(head):]
    if not digits:
        return f"{name}-2" if name else default_slice_name(today)
    return f"{head}{int(digits) + 1:0{len(digits)}d}"


def pick_marks(size) -> list:
    """The middle picked before the dish is moved (`overview.pick_area`)."""
    x0, y0, x1, y1 = pick_area(size)
    return [overlays.Polyline(
        points=np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), np.int32),
        closed=True, color=PICK_COLOR, thickness=1)]


def moved_words(shift_mm) -> str:
    """"Dish moved 2.31 mm left, 0.80 mm up", as the overview shows it."""
    dx, dy = shift_mm
    if math.hypot(dx, dy) < 0.01:
        return "Dish not moved."
    parts = []
    if abs(dx) >= 0.01:
        parts.append(f"{abs(dx):.2f} mm {'right' if dx > 0 else 'left'}")
    if abs(dy) >= 0.01:
        parts.append(f"{abs(dy):.2f} mm {'down' if dy > 0 else 'up'}")
    return "Dish moved " + ", ".join(parts) + "."


def _line_across(size, rho: float, theta: float) -> np.ndarray:
    """The ends of x cos(theta) + y sin(theta) = rho, far past the frame."""
    width, height = size
    reach = 2.0 * (width + height)
    normal = np.array((np.cos(theta), np.sin(theta)))
    along = np.array((-normal[1], normal[0]))
    middle = normal * rho
    return np.rint([middle - along * reach,
                    middle + along * reach]).astype(np.int32)


def alignment_marks(size, found: Corner | None) -> list:
    """The long cross through the middle of a frame of `size`, and the
    blade's two edges and corner when found."""
    width, height = size
    cx, cy = width / 2, height / 2
    marks = [overlays.Polyline(points=np.array(line, np.int32), closed=False,
                               color=CROSS_COLOR, thickness=1)
             for line in (((0, int(cy)), (width - 1, int(cy))),
                          ((int(cx), 0), (int(cx), height - 1)))]
    if found is not None:
        for edge in (found.across, found.up):
            marks.append(overlays.Polyline(
                points=_line_across(size, edge.rho, edge.theta),
                closed=False, color=BLADE_COLOR, thickness=1))
        u, v = found.point
        marks.append(overlays.Circle(center=(round(u), round(v)),
                                     radius=12, color=BLADE_COLOR,
                                     thickness=2))
    return marks


def blade_turns(found: Grid, across_px, up_px) -> tuple[float, float]:
    """Degrees the rows' lines are turned from the across blade and the
    columns' from the up blade, as the picture shows them: -90 to 90,
    clockwise on screen positive."""
    def turn(line_deg: float, blade) -> float:
        blade_deg = math.degrees(math.atan2(blade[1], blade[0]))
        return (line_deg - blade_deg + 90.0) % 180.0 - 90.0
    return (turn(found.rows.angle_deg, across_px),
            turn(found.cols.angle_deg, up_px))


def grid_angle_words(found, across_px, up_px) -> str:
    """Show grid angle's line: the cuts against the blade."""
    if across_px is None or up_px is None:
        return "The blade's angle is not measured: Calibrate first."
    if not isinstance(found, Grid):
        return "No grid found."
    rows, cols = blade_turns(found, across_px, up_px)
    return (f"Rows {rows:+.1f}° from the across blade · columns "
            f"{cols:+.1f}° from the up blade")


def blade_marks(size, across_px, up_px) -> list:
    """The blade's two directions as long lines through the picture's
    middle, for the cuts to be turned onto them by hand."""
    if across_px is None or up_px is None:
        return []
    width, height = size
    middle = np.array((width / 2, height / 2))
    reach = math.hypot(width, height)
    marks = []
    for blade in (across_px, up_px):
        way = np.asarray(blade, dtype=float)
        way = way / max(np.linalg.norm(way), 1e-9) * reach
        ends = np.rint(np.array((middle - way, middle + way))).astype(np.int32)
        marks.append(overlays.Polyline(points=ends, closed=False,
                                       color=BLADE_LINE_COLOR, thickness=2))
    return marks


def alignment_words(size, found: Corner | None) -> str:
    """Where the corner is from the middle, as the picture shows it."""
    if found is None:
        return "No blade found."
    width, height = size
    dx = found.point[0] - width / 2
    dy = found.point[1] - height / 2
    tilt = f"tilt {found.tilt_deg:.1f}°"
    if max(abs(dx), abs(dy)) <= ON_THE_MIDDLE_PX:
        return f"Corner on the middle · {tilt}"
    parts = []
    if abs(dx) > ON_THE_MIDDLE_PX:
        parts.append(f"{abs(dx):.0f} px {'right' if dx > 0 else 'left'}")
    if abs(dy) > ON_THE_MIDDLE_PX:
        parts.append(f"{abs(dy):.0f} px {'down' if dy > 0 else 'up'}")
    return f"Corner {', '.join(parts)} of the middle · {tilt}"
# The upper and lower cameras' pictures: no map, so a click moves nothing.
LOOK_HELP = MOUSE_HELP
# A pick's steps in order, each's button's words, and the one after it:
# what Confirm does one at a time and Auto one after another.
PICK_STEPS = ("cut", "drag", "pick", "wash", "repick", "deposit")
STEP_WORDS = {"cut": "Cut", "drag": "Drag out", "pick": "Pick up",
              "wash": "Wash", "repick": "Pick up again",
              "deposit": "Into the well"}
STEP_AFTER = dict(zip(PICK_STEPS, PICK_STEPS[1:] + PICK_STEPS[:1]))
MODES = ("Manual", "Confirm", "Auto")
# On the lower camera a double click picks up from the washing plate: it
# does not fit the picture there.
LOWER_HELP = MOUSE_HELP
# A frame's file name starts with its camera's word; the microscope's
# keeps "frame", as before there were three.
FRAME_WORDS = {"microscope": "frame", "upper": "upper", "lower": "lower"}


class _ContinueDialog(QDialog):
    """Continue: the cuboid picked next, by its slice name (the rules'
    choice first), and the well it goes into (the next empty one first)."""

    def __init__(self, cells: list[str], cell: str | None, wells: list[str],
                 well: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Continue")
        column = QVBoxLayout(self)
        self.cells = QComboBox(self)
        self.cells.addItems(cells)
        if cell in cells:
            self.cells.setCurrentText(cell)
        self.wells = QComboBox(self)
        self.wells.addItems(wells)
        self.wells.setCurrentText(well)
        row = QHBoxLayout()
        row.addWidget(labeled("Pick", self.cells))
        row.addWidget(labeled("Into well", self.wells))
        column.addLayout(row)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel, parent=self)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            "Continue")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        column.addWidget(buttons)

    def choice(self) -> tuple[str, str]:
        return self.cells.currentText(), self.wells.currentText()


class _SlotDialog(QDialog):
    """What stands in a slot and whether on a platform: the microscope, the
    lower camera, then a search over every definition, the usual ones first.
    `chosen` is `deck.contents`' word (a device, a load name, "" for Empty
    slot), `platform` the switch."""

    def __init__(self, slot: int, current: str, platform: bool,
                 parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(f"Slot {slot}")
        self.resize(460, 560)
        self.chosen: str | None = None
        self._current = current
        _custom, known = catalogue()
        names = ([n for n in FREQUENT if n in known]
                 + sorted(n for n in known if n not in FREQUENT))
        column = QVBoxLayout(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search labware")
        self.search.textChanged.connect(self._filter)
        column.addWidget(self.search)
        self.list = QListWidget(self)
        for device in slice_deck.DEVICES:
            item = QListWidgetItem(f"{slice_deck.NAMES[device]}\n"
                                   f"{DEVICE_USES[device]}")
            item.setData(Qt.ItemDataRole.UserRole, device)
            self.list.addItem(item)
            if device == current:
                self.list.setCurrentItem(item)
        for name in names:
            definition = known[name]
            item = QListWidgetItem(f"{definition.display_name}\n"
                                   f"{facts(definition)}")
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.list.addItem(item)
            if name == current:
                self.list.setCurrentItem(item)
        self.list.itemDoubleClicked.connect(lambda _item: self._accept())
        column.addWidget(self.list, 1)
        self.platform = Switch("On a platform", checked=platform,
                               parent=self)
        column.addWidget(self.platform)
        buttons = QDialogButtonBox(self)
        put = buttons.addButton("Put in slot",
                                QDialogButtonBox.ButtonRole.AcceptRole)
        put.setDefault(True)
        empty = buttons.addButton("Empty slot",
                                  QDialogButtonBox.ButtonRole.DestructiveRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        put.clicked.connect(self._accept)
        empty.clicked.connect(self._empty)
        buttons.rejected.connect(self.reject)
        column.addWidget(buttons)

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        for row in range(self.list.count()):
            item = self.list.item(row)
            found = f"{item.text()} {item.data(Qt.ItemDataRole.UserRole)}"
            item.setHidden(not all(w in found.lower() for w in words))

    def _accept(self) -> None:
        # Nothing chosen in the list: what stands there stays, so the
        # platform alone can be switched.
        item = self.list.currentItem()
        self.chosen = (item.data(Qt.ItemDataRole.UserRole) if item is not None
                       else self._current)
        self.accept()

    def _empty(self) -> None:
        self.chosen = ""
        self.accept()


class SliceWindow(QMainWindow):
    def __init__(self, rig: Rig, bindings: dict | None = None):
        super().__init__()
        self.setWindowTitle("Slice picking")
        self.rig = rig
        self.state = rig.state
        self.bindings = bindings or {}
        # The camera open, its device and its role; `shown` is the role
        # chosen, which `role` follows once the camera has opened.
        self.camera = None
        self.device: str | None = None
        self.role: str | None = None
        self.shown = (self.state.shown if self.state.shown in ROLES
                      else "microscope")
        self._worker = None
        # When the job in hand began, for the footer's running line.
        self._busy_since: float | None = None
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(1000)
        self._busy_timer.timeout.connect(self._show_busy)
        self._opening = None
        self._opening_for: tuple | None = None
        self._looking = None
        self._reading = None
        self._lighting = None
        self._then = None
        self._deck_shown = None
        # A stop sent to the robot, and whether the job in hand was stopped.
        self._stopping: Worker | None = None
        self._stopped = False
        self._robot_word = "Connecting to the robot…"
        self._pose: tuple | None = None
        self._target: tuple | None = None
        # The surface measured on Heights, and the stage lowering the tool
        # (`surface.STAGES`), None until it is over the surface.
        self._surface_device = SURFACE_ORDER[0]
        self._stage: int | None = None
        # The well Tip go to well reached: (slot, well, x, y), so that a
        # Dispense there fills it.
        self._at_well: tuple | None = None

        self.view = CameraView()
        self.view.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.view.set_mouse_help(MOUSE_HELP)
        self.view.double_click_fits = False
        self.view.pan_enabled = False

        self.gauge = TipGauge(capacity_ul=300.0)
        self.view.add_top_left_widget(self.gauge)
        self.role_buttons = {}
        self.role_group = QButtonGroup(self)
        self.role_group.setExclusive(True)
        for role in ROLES:
            button = secondary_button(NAMES[role])
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _on, r=role: self._show_role(r))
            self.role_group.addButton(button)
            self.view.add_top_widget(button)
            self.role_buttons[role] = button
        self.light_button = secondary_button("Light")
        self.light_button.setCheckable(True)
        self.light_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.light_button.clicked.connect(self._toggle_lights)
        self.view.add_top_widget(self.light_button)
        self.stop_button = danger_button("STOP")
        self.stop_button.setToolTip("Stops the robot at once (Esc).")
        self.stop_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stop_button.clicked.connect(self._stop)
        self.view.add_top_widget(self.stop_button)

        self.pad = JogPad()
        self.pad.set_bindings(self.bindings)
        self.pad.set_key_lines(self._key_lines())
        self.pad.jog.connect(self._jog)
        self.pad.undo.connect(self._undo)
        self.pad.step_changed.connect(self._step_changed)
        self.view.add_corner_widget(self.pad)
        self._step_changed(self.pad.step)

        # One page of cards per step (`steps`), beside the picture.
        self.pages: dict[str, QWidget] = {}
        self.page_banners: dict[str, Banner] = {}
        self.page_bodies: dict[str, QWidget] = {}
        self.side = QStackedWidget()
        self.side.setMinimumWidth(SIDE_WIDTH + 16)
        cards = {"connect": (self._robot_card, self._camera_card),
                 "deck": (self._deck_card, self._heights_card),
                 "tip": (self._tip_card, self._calibration_card,
                         self._tool_card),
                 "heights": (self._surface_card,),
                 "slice": (self._overview_card, self._grid_card),
                 "plate": (self._plate_card, self._well_card),
                 "picking": (self._picking_card, self._pick_settings_card),
                 "manual": (self._manual_card, self._liquid_card,
                            self._frames_card)}
        for step in (*STEPS, "manual"):
            self.side.addWidget(self._page(step, cards[step]))
        self.move_page = self._move_page()
        self.side.addWidget(self.move_page)
        self.pages["dish"] = self.move_page

        # The stages on top; Setup's own steps under them while it is shown.
        self.stage_bar = StepBar([TITLES[stage] for stage in STAGES])
        self.stage_bar.clicked.connect(lambda n: self._show_stage(STAGES[n]))
        # Manual is a tab, no step: a triangle, not a number.
        self.stage_bar.chips[STAGES.index(MANUAL)].triangle = True
        self.step_bar = StepBar([TITLES[step] for step in SETUP])
        self.step_bar.clicked.connect(lambda n: self._show_step(SETUP[n]))
        self.footer = Footer()
        self.footer.back_clicked.connect(lambda: self._step_by(-1))
        self.footer.next_clicked.connect(lambda: self._step_by(1))

        central = QWidget()
        frame = QVBoxLayout(central)
        frame.setContentsMargins(0, 0, 0, 0)
        frame.setSpacing(0)
        frame.addWidget(self.stage_bar)
        frame.addWidget(self.step_bar)
        frame.addWidget(FeedRow(self.view, self.side), 1)
        frame.addWidget(self.footer)
        self.setCentralWidget(central)
        self.step: str = STEPS[0]
        self._step_chosen = False
        self._navigation: tuple | None = None
        # Each step done at the last look, so that Slice and Plate done go on
        # by themselves (`_go_on`); the last Setup step shown.
        self._was_done: dict[str, bool] = {}
        self._setup_step = SETUP[0]
        self._bind_keys()
        QApplication.instance().focusChanged.connect(self._focus_moved)
        # Enter in a field, or a click anywhere else, takes the keyboard off
        # it, so the robot's keys work again (`eventFilter`).
        QApplication.instance().installEventFilter(self)

        self._found: Corner | None = None
        # The grid last looked for (`grid`): found, or why not.
        self._grid: Grid | GridNotFound | None = None
        self._gridding: Worker | None = None
        # The overview (`overview`): its first picture, and the slice's
        # names of the grid's cells.
        self._reference: np.ndarray | None = None
        # The Dish page's Show overview: the upper picture to be blended
        # once its camera opens.
        self._blend_wanted = False
        self._names: dict[str, str] = {}
        self._turn = 0.0
        self._overviewing: Worker | None = None
        self._matching: Worker | None = None
        self._match_dialog: MatchDialog | None = None
        # Moving the dish: the phase ("move", "upper", "micro" or None),
        # the grid and microscope frame before, the cuts' turn last seen
        # while moving, the rim after, and the look or step in hand.
        self._moving: str | None = None
        self._before: tuple[Grid, np.ndarray] | None = None
        self._move_turn: float | None = None
        self._move_seen = False
        self._move_rim: Dish | None = None
        self._move_look: Worker | None = None
        self._move_work: Worker | None = None
        self._move_due = False
        # Where the numbering is known: a grid named and the microscope's
        # frame it was found on. Manual left with the picture changed: the
        # dish is calibrated again, from the frame Manual was entered with.
        self._known: tuple[Grid, np.ndarray] | None = None
        self._grid_frame: np.ndarray | None = None
        self._manual_from: tuple[Grid, np.ndarray] | None = None
        self._must_calibrate = False
        # The cuboid chosen in Continue, by its slice name, over the rules'.
        self._chosen_cell: str | None = None
        # The cuboid Cut was last made on, for Drag out.
        self._cut_cell: str | None = None
        # The drag's shift on the picture, for Pick up's look at the spot.
        self._drag_shift_px: tuple[float, float] | None = None
        # The washing plate's count (`wash`): due once the lower camera is
        # shown after a wash, the worker counting, and what it found.
        self._counter = wash.Counter(mock=self.rig.mock)
        self._count_due = False
        self._counting: Worker | None = None
        self._wash_count: wash.Count | None = None
        # The cuboid in the tip, by its slice name, from Pick up to the well;
        # and the well's photo due once the upper camera is shown.
        self._carrying: str | None = None
        # The pick's step next (`PICK_STEPS`), whichever way the last was
        # made; Auto running, a pause asked for, a step waiting for the
        # microscope's picture.
        self._phase = "cut"
        self._auto = False
        self._pause_asked = False
        self._phase_due = False
        self._photo_due: str | None = None
        self._photographing: Worker | None = None
        self._manual_check: Worker | None = None
        # The page Manual was opened from, and goes back to; and Picking's
        # picture to be looked at again once Picking is shown.
        self._manual_return = "picking"
        self._manual_pending = False
        # Cutting with the heights not measured, once agreed to: for as
        # long as the program runs.
        self._heights_agreed = False
        self._manual_check_due = False
        self._move_timer = QTimer(self)
        self._move_timer.setInterval(MOVE_LOOK_MS)
        self._move_timer.timeout.connect(self._look_while_moving)
        self._finding: Future | None = None
        self._finder = ThreadPoolExecutor(1, thread_name_prefix="blade")
        # Show grid angle: the cuts looked for on the live microscope.
        self._angle_finder = ThreadPoolExecutor(1, thread_name_prefix="grid")
        self._angle_looking: Future | None = None
        self._angle_grid = None
        self._angle_timer = QTimer(self)
        self._angle_timer.setInterval(GRID_ANGLE_MS)
        self._angle_timer.timeout.connect(self._look_for_grid_angle)
        self._crosshair_before = True
        self._align_timer = QTimer(self)
        self._align_timer.setInterval(ALIGN_MS)
        self._align_timer.timeout.connect(self._look_for_blade)
        self._align_limit = QTimer(self)
        self._align_limit.setSingleShot(True)
        self._align_limit.setInterval(ALIGN_LIMIT_MS)
        self._align_limit.timeout.connect(self._align_too_long)
        self._align_notice: QMessageBox | None = None
        self._hand_notice: QMessageBox | None = None

        self._monitor = QTimer(self)
        self._monitor.setInterval(LOOK_MS)
        self._monitor.timeout.connect(self._look)
        self._monitor.start()
        self._look()
        self._fill_devices()
        self._refresh()

    # -- the steps -----------------------------------------------------------

    def _page(self, step: str, builders) -> QWidget:
        """A step's page: the banner of its first unmet need, then its
        cards, which are disabled while that need is not met."""
        page = QWidget()
        page.setObjectName("plain")
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(SPACING)
        banner = Banner("", "warn", page)
        go = banner.add_action("")
        go.clicked.connect(lambda _on=False, s=step: self._meet_need(s))
        banner.go = go
        banner.hide()
        column.addWidget(banner)
        inner = QWidget()
        inner.setObjectName("plain")
        inner.setFixedWidth(SIDE_WIDTH)
        cards = QVBoxLayout(inner)
        cards.setContentsMargins(0, 0, 0, 0)
        cards.setSpacing(SPACING)
        for build in builders:
            cards.addWidget(build())
        cards.addStretch(1)
        column.addWidget(scroll_column(inner, SIDE_WIDTH), 1)
        self.pages[step] = page
        self.page_banners[step] = banner
        self.page_bodies[step] = inner
        return page

    def _facts(self) -> Facts:
        rig = self.rig
        problems = rig.deck_problems()
        return Facts(connected=rig.ready,
                     tip_on=rig.tip.attached if rig.ready else None,
                     calibrated=self._microscope_map() is not None,
                     microscope_placed=self.state.microscope_slot is not None,
                     deck_problem=problems[0] if problems else "",
                     surfaces_measured=surface.all_measured(self.state),
                     numbered=self._numbered(),
                     plate_aligned=self._plate_aligned())

    def _numbered(self) -> bool:
        held = self.state.slice_overview
        return (held is not None and held.lattice is not None
                and self.state.overview_match is not None)

    def _plate_aligned(self) -> bool:
        chosen = self.wells.chosen()
        return (chosen is not None
                and self.rig.plate_fit(int(chosen[0]), chosen[2]) is not None)

    def _show_step(self, step: str, *, force: bool = False) -> None:
        if self._moving is not None:
            self.refuse("Finish or cancel moving the dish first.")
            self._refresh()
            return
        if self.step in ASIDE and not force:
            back = (self._manual_return if self.step == "manual"
                    else "picking")
            self.refuse(f"Go back to {TITLES[back]} first.")
            self._refresh()
            return
        self._step_chosen = True
        self.step = step
        if step in SETUP:
            self._setup_step = step
        self.side.setCurrentWidget(self.pages[step])
        self._follow_step_camera()
        if step == "picking" and self._manual_pending:
            # Manual was opened from Picking: the picture looked at again.
            self._manual_pending = False
            self._manual_check_due = True
            if self.shown != "microscope":
                self._show_role("microscope")
            self._check_after_manual()
        self._refresh()

    def _show_stage(self, stage: str) -> None:
        """A tab on the top bar: Setup on the step last shown there; Manual
        from wherever this is."""
        if stage == MANUAL:
            self._enter_manual()
            return
        self._show_step(self._setup_step if stage == "setup" else stage)

    def _step_by(self, delta: int) -> None:
        if self.step not in STEPS:
            return
        index = STEPS.index(self.step) + delta
        if 0 <= index < len(STEPS):
            self._show_step(STEPS[index])

    def _go_on(self, states) -> None:
        """Slice done: water in the dish, then Picking. Only as it becomes
        done on its own page. Plate done stays shown: a well is tried there
        after the corners (the operator, 2026-12-29)."""
        for step, after in (("slice", "picking"),):
            was = self._was_done.get(step)
            done = states[step].done
            self._was_done[step] = done
            if was is False and done and self.step == step \
                    and self._moving is None:
                if step == "slice":
                    self.tell("Slice numbered. Add water to the dish.")
                QTimer.singleShot(0, lambda a=after: self._show_step(a))

    def _meet_need(self, step: str) -> None:
        """The banner's button: to the step that meets the need."""
        where = steps.state(step, self._facts()).need_step
        if where:
            self._show_step(where)

    def _show_steps(self) -> None:
        """Each step's mark, the banner of the shown one's need, and Next.
        Until a step is chosen, the first not done is shown."""
        facts = self._facts()
        if not self._step_chosen and self._moving is None \
                and self.step not in (*ASIDE, MANUAL):
            first = steps.first_open(facts)
            changed = first != self.step
            self.step = first
            if self.step in SETUP:
                self._setup_step = self.step
            self.side.setCurrentWidget(self.pages[self.step])
            if changed:
                QTimer.singleShot(0, self._follow_step_camera)
        states = {step: steps.state(step, facts)
                  for step in (*STEPS, *ASIDE, MANUAL)}
        self._go_on(states)
        stage = stage_of(self.step)
        setup_done = all(states[step].done or step in OPTIONAL
                         for step in SETUP)
        self.stage_bar.set_state(STAGES.index(stage),
                                 [setup_done, states["plate"].done,
                                  states["slice"].done, False, False])
        self.step_bar.setVisible(stage == "setup")
        self.step_bar.set_state(SETUP.index(self._setup_step),
                                [states[step].done for step in SETUP])
        for step, state in states.items():
            if step not in self.page_banners:
                continue
            banner = self.page_banners[step]
            banner.setVisible(bool(state.need))
            if state.need:
                banner.set_text(state.need)
                banner.go.setText(f"Go to {TITLES[state.need_step]}")
            self.page_bodies[step].setEnabled(not state.need)
        current = states[self.step]
        last = self.step == STEPS[-1]
        # Laid out again only when it changed: this runs at each pose read.
        aside = self._moving is not None or self.step in (*ASIDE, MANUAL)
        navigation = (self.step != STEPS[0] and not aside,
                      not last and not aside,
                      current.done or self.step in OPTIONAL)
        if navigation != self._navigation:
            self._navigation = navigation
            self.footer.set_navigation(back=navigation[0], next=navigation[1],
                                       next_enabled=navigation[2])
        if self._show_busy():
            return
        self.footer.set_reason(
            "" if current.done or last
            else current.need or ("" if self.step in OPTIONAL
                                  else current.todo))

    def _show_busy(self) -> bool:
        """On the Tip page, while a job runs, the footer's left says so and
        for how long: some of its jobs take a while. True while shown."""
        worker = self._worker
        if worker is None or self.step not in BUSY_SHOWN:
            self._busy_since = None
            self._busy_timer.stop()
            if self.footer.tone == "busy":
                self.footer.clear_status()
            return False
        if self._busy_since is None:
            self._busy_since = time.monotonic()
            self._busy_timer.start()
        what = worker.what or "working"
        seconds = int(time.monotonic() - self._busy_since)
        self.footer.set_status(
            "Running", f"{what[:1].upper()}{what[1:]}… {seconds} s",
            tone="busy")
        return True

    # -- the cards -----------------------------------------------------------

    def _robot_card(self) -> QWidget:
        """The robot's address, in the main program's settings.json
        (`address`), and its robot session."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Robot", 3, box))
        row = QHBoxLayout()
        self.address_field = QLineEdit(address.shown(*self.rig.address), box)
        self.address_field.setPlaceholderText("169.254.10.20")
        self.address_field.returnPressed.connect(self._save_address)
        self.address_save = secondary_button("Save", box)
        self.address_save.clicked.connect(self._save_address)
        row.addWidget(labeled("Address", self.address_field), 1)
        row.addWidget(self.address_save, 0, Qt.AlignmentFlag.AlignBottom)
        column.addLayout(row)
        robot = QHBoxLayout()
        self.robot_line = muted_label("", box)
        robot.addWidget(self.robot_line, 1)
        self.home_button = secondary_button("Home and connect", box)
        self.home_button.clicked.connect(self._home)
        robot.addWidget(self.home_button)
        column.addLayout(robot)
        return box

    def _camera_card(self) -> QWidget:
        """Which attached device each camera is, and how the upper and the
        lower camera's frames are turned (`cameras.Rotated`)."""
        box = card(self)
        box.layout().addWidget(heading("Cameras", 3, box))
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.devices = {}
        self.rotations = {}
        for row, role in enumerate(ROLES):
            grid.addWidget(QLabel(NAMES[role], box), row, 0)
            chooser = select(box)
            chooser.activated.connect(
                lambda _index, r=role: self._device_chosen(r))
            grid.addWidget(chooser, row, 1)
            self.devices[role] = chooser
            if role not in cameras.ROTATABLE:
                continue
            turn = select(box)
            turn.setToolTip("How this camera's picture is turned.")
            for degrees in cameras.ROTATIONS:
                turn.addItem(cameras.ROTATION_WORDS[degrees], degrees)
            turn.activated.connect(
                lambda _index, r=role: self._rotation_chosen(r))
            grid.addWidget(turn, row, 2)
            self.rotations[role] = turn
        box.layout().addLayout(grid)
        self._show_rotations()
        return box

    def _deck_card(self) -> QWidget:
        """Each slot's contents and platform, by a click on it
        (`_SlotDialog`)."""
        box = card(self)
        body = box.layout()
        body.addWidget(heading("Deck", 3, box))
        body.addWidget(muted_label("Click a slot to choose what stands in "
                                   "it.", box))
        self.deck = SlotChooser(box)
        self.deck.slot_clicked.connect(self._slot_clicked)
        body.addWidget(self.deck)
        return box

    def _heights_card(self) -> QWidget:
        """The platforms' one height and the devices' surfaces, as typed
        until measured; one Save (Enter in a field)."""
        box = card(self)
        body = box.layout()
        body.addWidget(heading("Heights", 3, box))
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        state = self.state
        self.platform_height = number_field(
            box, state.platform_height_mm, HEIGHT_SPAN)
        self.surface_fields = {
            device: number_field(
                box, getattr(state, f"{device}_surface_mm"), HEIGHT_SPAN)
            for device in slice_deck.DEVICES}
        # The lower camera's first, the microscope's under it, as on the
        # bench's list.
        rows = [("Platform, mm", self.platform_height)] + [
            (f"{slice_deck.NAMES[device]} surface, mm",
             self.surface_fields[device])
            for device in SURFACE_ORDER]
        for row, (text, field) in enumerate(rows):
            grid.addWidget(QLabel(text, box), row, 0)
            grid.addWidget(field, row, 2)
            field.lineEdit().returnPressed.connect(self._save_heights)
        body.addLayout(grid)
        save = QHBoxLayout()
        save.addStretch(1)
        self.heights_save = secondary_button("Save", box)
        self.heights_save.clicked.connect(self._save_heights)
        save.addWidget(self.heights_save)
        body.addLayout(save)
        return box

    def _surface_card(self) -> QWidget:
        """A device's surface touched with the tool (`surface`): Move the
        tool over it, then lowered stage by stage, each touch raising it by
        that stage's step, and the last touch saved."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Surface", 3, box))
        row = QHBoxLayout()
        group = QButtonGroup(box)
        group.setExclusive(True)
        self.surface_buttons = {}
        for device in SURFACE_ORDER:
            button = secondary_button(slice_deck.NAMES[device], box)
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(
                lambda _on, d=device: self._choose_surface(d))
            group.addButton(button)
            row.addWidget(button)
            self.surface_buttons[device] = button
        row.addStretch(1)
        column.addLayout(row)
        self.surface_line = muted_label("", box)
        column.addWidget(self.surface_line)
        self.surface_move = primary_button("Move the tool over it", box)
        self.surface_move.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.surface_move.clicked.connect(self._to_surface)
        column.addWidget(self.surface_move)
        self.stage_line = QLabel("", box)
        self.stage_line.setWordWrap(True)
        column.addWidget(self.stage_line)
        steps_row = QHBoxLayout()
        self.surface_up = secondary_button("Up", box)
        self.surface_down = secondary_button("Down", box)
        for button, name, sign in ((self.surface_up, "chevron-up", 1),
                                   (self.surface_down, "chevron-down", -1)):
            button.setIcon(icon(name, COLORS["text"], 20, stroke=2.2))
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(lambda _on, s=sign: self._surface_step(s))
            steps_row.addWidget(button)
        steps_row.addStretch(1)
        # Its widest words first, for its width.
        self.touch_button = primary_button("Save surface", box)
        whole(self.touch_button)
        self.touch_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.touch_button.clicked.connect(self._touches)
        steps_row.addWidget(self.touch_button)
        column.addLayout(steps_row)
        return box

    def _choose_surface(self, device: str) -> None:
        if device != self._surface_device:
            self._surface_device = device
            self._stage = None
        self._follow_step_camera()
        self._refresh()

    def _follow_step_camera(self) -> None:
        """The camera the shown step's page looks with (`STEP_CAMERA`,
        Heights' by the surface chosen), unless a run holds the robot or the
        dish is being moved: then the picture stays as it is."""
        if self.step == "heights":
            role = SURFACE_CAMERA.get(self._surface_device)
        else:
            role = STEP_CAMERA.get(self.step)
        if (role is None or role == self.shown or self._moving is not None
                or self.rig.lease.holding_run):
            return
        self._show_role(role)

    def _placed_surfaces(self) -> list[str]:
        return [device for device in SURFACE_ORDER
                if slice_deck.slot_of(self.state, device) is not None]

    def _to_surface(self) -> None:
        device = self._surface_device
        pixel_map = (self._microscope_map()
                     if device == slice_deck.MICROSCOPE else None)
        size = self._size() if pixel_map is not None else None
        self._stage = None
        self._run(lambda: self.rig.to_surface(device, pixel_map, size),
                  "moving over the surface", then=self._over_surface)

    def _over_surface(self, _result) -> None:
        self._set_stage(0)

    def _set_stage(self, stage: int) -> None:
        """A stage begun with the pad on its step (the status plate's STEP),
        which the pad changes."""
        self._stage = stage
        self.pad.set_step(surface.STAGES[stage][1], emit=True)

    def _surface_step(self, sign: int) -> None:
        if self._stage is None:
            return
        mm = self.pad.step
        self._run(lambda: self.rig.step_z(sign, mm), "lowering to the surface")

    def _touches(self) -> None:
        """Up by this stage's step and on to the next; Save surface at the
        last."""
        if self._stage is None:
            return
        if self._stage < len(surface.STAGES) - 1:
            mm = self.pad.step
            self._run(lambda: self.rig.step_z(1, mm), "lowering to the surface",
                      then=self._next_stage)
            return
        self._save_surface()

    def _next_stage(self, _result) -> None:
        if self._stage is not None:
            self._set_stage(min(self._stage + 1, len(surface.STAGES) - 1))

    def _save_surface(self) -> None:
        device = self._surface_device
        name = slice_deck.NAMES[device]
        if self._pose is not None and surface.big_change(
                self.state, device, self._pose[2]):
            old = surface.surface(self.state, device)
            answer = QMessageBox.question(
                self, "Save this surface?",
                f"Z {self._pose[2]:.2f} is {abs(self._pose[2] - old):.1f} mm "
                f"from Z {old:.2f}, the {name.lower()} surface stored.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._run(lambda: self.rig.save_surface(device), "saving the surface",
                  then=self._surface_saved)

    def _surface_saved(self, _result) -> None:
        self._stage = None
        device = self._surface_device
        field = self.surface_fields[device]
        field.setValue(surface.surface(self.state, device))
        # The next device to measure, if one is left.
        left = [d for d in self._placed_surfaces()
                if surface.measured_at(self.state, d) is None]
        if left:
            self._surface_device = left[0]
            self._follow_step_camera()

    def _surface_words(self) -> tuple[str, str]:
        """The chosen surface's line and the stage's."""
        device = self._surface_device
        slot = slice_deck.slot_of(self.state, device)
        name = slice_deck.NAMES[device]
        if slot is None:
            return f"The {name.lower()} is on no slot.", ""
        z = surface.surface(self.state, device)
        when = surface.measured_at(self.state, device)
        line = (f"Slot {slot} · Z {z:.2f} · " +
                (f"measured {surface.ago(when)}" if when else "typed"))
        taken, _measured = surface.reference(self.state, device)
        if taken != z:
            line += f" · calibrated at Z {taken:.2f}"
        if self._stage is None:
            return line, "Move the tool over it first."
        title = surface.STAGES[self._stage][0]
        last = self._stage == len(surface.STAGES) - 1
        until = "is close" if self._stage == 0 else "touches"
        return line, (f"{self._stage + 1}. {title}. Lower until the tool "
                      f"{until}." +
                      (" Then save." if last else ""))

    def _show_surface(self, free: bool, tip_on: bool) -> None:
        placed = self._placed_surfaces()
        if not tip_on:
            self._stage = None
        if placed and self._surface_device not in placed:
            self._surface_device, self._stage = placed[0], None
        for device, button in self.surface_buttons.items():
            button.setChecked(device == self._surface_device)
            button.setEnabled(device in placed and not self.rig.lease.busy)
        line, stage = self._surface_words()
        self.surface_line.setText(line)
        self.stage_line.setText(stage)
        here = self._surface_device in placed
        self.surface_move.setEnabled(free and tip_on and here)
        lowering = free and tip_on and here and self._stage is not None
        for button in (self.surface_up, self.surface_down, self.touch_button):
            button.setEnabled(lowering)
        self.touch_button.setText(TOUCH_WORDS[min(self._stage or 0,
                                                  len(TOUCH_WORDS) - 1)])

    def _tip_card(self) -> QWidget:
        """The tip is put on by hand and then told to the robot
        (`Rig.register_manual_tip`); taking it off is the robot's eject."""
        box = card(self)
        body = box.layout()
        body.addWidget(heading("Tip", 3, box))
        tip = QHBoxLayout()
        self.tip_length = number_field(
            box, self.state.manual_tip_length_mm,
            manual_tip.LENGTH_RANGE_MM, decimals=2, step=0.1)
        self.tip_length.setToolTip(
            "From the end of the nozzle to the end of the tip.")
        self.manual_tip_button = primary_button("Manual tip on", box)
        self.manual_tip_button.clicked.connect(self._manual_tip)
        tip.addWidget(labeled("Tip length, mm", self.tip_length))
        tip.addWidget(self.manual_tip_button, 1, Qt.AlignmentFlag.AlignBottom)
        body.addLayout(tip)

        tip_buttons = QHBoxLayout()
        self.drop_button = secondary_button("Drop in place", box)
        self.drop_button.clicked.connect(
            lambda: self._run(self.rig.drop_in_place, "dropping the tip"))
        self.trash_button = secondary_button("Drop in trash", box)
        self.trash_button.clicked.connect(
            lambda: self._run(self.rig.drop_in_trash, "dropping the tip"))
        for button in (self.drop_button, self.trash_button):
            tip_buttons.addWidget(button)
        body.addLayout(tip_buttons)
        self.tip_line = muted_label("", box)
        reserve(self.tip_line)
        body.addWidget(self.tip_line)
        return box

    def _calibration_card(self) -> QWidget:
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Calibration", 3, box))
        self.map_line = muted_label("", box)
        self.map_line.setWordWrap(True)
        column.addWidget(self.map_line)
        self.align_switch = Switch("Align the blade", parent=box)
        self.align_switch.setToolTip(
            "A long cross at the middle of the picture and the blade found.")
        self.align_switch.toggled.connect(self._align_toggled)
        column.addWidget(self.align_switch)
        self.align_line = muted_label("", box)
        reserve(self.align_line)
        column.addWidget(self.align_line)
        self.focus_button = secondary_button("Find focus", box)
        self.focus_button.setToolTip(
            "The tool up and down 0.5 mm to where the blade is sharpest.")
        self.focus_button.clicked.connect(self._find_focus)
        column.addWidget(self.focus_button)
        self.calibrate_button = primary_button("Calibrate", box)
        self.calibrate_button.clicked.connect(self._calibrate)
        column.addWidget(self.calibrate_button)
        self.sample_line = muted_label("", box)
        column.addWidget(self.sample_line)
        row = QHBoxLayout()
        self.save_sample_button = secondary_button("Save position", box)
        self.save_sample_button.clicked.connect(
            lambda: self._run(self.rig.save_sample, "saving the position"))
        self.sample_button = secondary_button("Go to sample", box)
        self.sample_button.clicked.connect(self._to_sample)
        row.addWidget(self.save_sample_button)
        row.addWidget(self.sample_button)
        column.addLayout(row)
        return box

    def _tool_card(self) -> QWidget:
        """The tool's points from the robot's axis (`tool`): the axis once,
        with no tool on; the needle after each calibration; the holder
        typed."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Tool", 3, box))
        self.axis_line = muted_label("", box)
        self.axis_line.setWordWrap(True)
        column.addWidget(self.axis_line)
        self.axis_button = secondary_button("Measure the axis", box)
        self.axis_button.setToolTip(
            "With no tool on: the nozzle's end near the focus, in the middle "
            "of the picture.")
        self.axis_button.clicked.connect(
            lambda: self._measure(self.rig.measure_axis, "measuring the axis"))
        column.addWidget(self.axis_button)
        self.needle_line = muted_label("", box)
        self.needle_line.setWordWrap(True)
        column.addWidget(self.needle_line)
        self.needle_button = secondary_button("Measure the needle", box)
        self.needle_button.setToolTip(
            "The tool down 1 mm to the needle's focus and back: after each "
            "calibration.")
        self.needle_button.clicked.connect(
            lambda: self._measure(self.rig.measure_needle,
                                  "measuring the needle"))
        column.addWidget(self.needle_button)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        held = self.state.holder_in_l_mm or (0.0, 0.0)
        self.holder_fields = (
            number_field(box, held[0], HOLDER_SPAN, decimals=3, step=0.01),
            number_field(box, held[1], HOLDER_SPAN, decimals=3, step=0.01),
            number_field(box, self.state.holder_radius_mm or 0.0,
                         (0.0, 10.0), decimals=3, step=0.01))
        names = ("Holder along the blade, mm", "Holder across it, mm",
                 "Holder radius, mm")
        for row, (text, field) in enumerate(zip(names, self.holder_fields)):
            grid.addWidget(QLabel(text, box), row, 0)
            grid.addWidget(field, row, 2)
            field.lineEdit().returnPressed.connect(self._save_holder)
        column.addLayout(grid)
        save = QHBoxLayout()
        save.addStretch(1)
        self.holder_save = secondary_button("Save", box)
        self.holder_save.clicked.connect(self._save_holder)
        save.addWidget(self.holder_save)
        column.addLayout(save)
        self.points_line = muted_label("", box)
        self.points_line.setWordWrap(True)
        column.addWidget(self.points_line)
        # Not shown: the plate's alignment by hand gives the holder's offset
        # from the axis (A1 centered learns it), so neither the axis nor the
        # holder typed is wanted on the way. Their code stays.
        for widget in (self.axis_line, self.axis_button, self.holder_save,
                       *self.holder_fields):
            widget.setVisible(False)
        for row in range(grid.rowCount()):
            item = grid.itemAtPosition(row, 0)
            if item is not None and item.widget() is not None:
                item.widget().setVisible(False)
        return box

    def _measure(self, measure, what: str) -> None:
        if not self._microscope_shown():
            self.refuse("Show the microscope first.")
            return
        self._target = None
        self._run(measure, what, run=True, camera=self.camera,
                  device=self.device)

    def _save_holder(self) -> None:
        along, across, radius = (field.value() for field in self.holder_fields)
        for field in self.holder_fields:
            field.clearFocus()
        try:
            self.rig.set_holder(along, across, radius)
        except SliceRefused as exc:
            self.refuse(str(exc))
            return
        self.tell("Holder saved.")
        self._refresh()

    def _tool_lines(self) -> tuple[str, str, str]:
        """The axis, the needle and the points, as the card says them."""
        state = self.state
        found = tool.points(state)
        if state.axis_pixel is None:
            axis = "Axis: not measured."
        elif found.corner is None and state.matrix is not None:
            axis = "Axis: of another camera. Measure it again."
        else:
            when = state.axis_measured_at
            axis = ("Axis measured " + (when.astimezone().strftime(
                "%d %b %H:%M") if when else "?") + ".")
        if state.needle_in_l_mm is None:
            needle = "Needle: not measured."
        elif state.needle_map_at != state.map_measured_at:
            needle = "Needle: measure it again since the calibration."
        else:
            needle = ("Needle {:.3f}, {:.3f} mm from the corner, along and "
                      "across the blade.".format(*state.needle_in_l_mm))
        rows = []
        for name, offset in (("Corner", found.corner),
                             ("Needle", found.needle),
                             ("Holder", found.holder)):
            if offset is not None:
                rows.append(f"{name} X {offset[0]:+.3f}  Y {offset[1]:+.3f}")
        if rows:
            rows.insert(0, "From the axis, mm:")
        if found.blade_deg is not None:
            rows.append(f"Blade at {found.blade_deg:.1f}° from X")
        return axis, needle, "\n".join(rows)

    def _grid_card(self) -> QWidget:
        """The grid the slice was chopped into, found on the microscope's
        picture (`grid`): the cuboids' size and the cells' corner angle,
        then Find grid; drawn over the picture until found again."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Grid", 3, box))
        self.grid_angle_switch = Switch("Show grid angle", parent=box)
        self.grid_angle_switch.setToolTip(
            "The cuts found on the live microscope against the blade's "
            "angle at the calibration.")
        self.grid_angle_switch.toggled.connect(self._grid_angle_toggled)
        column.addWidget(whole(self.grid_angle_switch))
        self.grid_angle_line = muted_label("", box)
        self.grid_angle_line.setWordWrap(True)
        reserve(self.grid_angle_line)
        column.addWidget(self.grid_angle_line)
        fields = QHBoxLayout()
        self.cuboid_size = QComboBox(box)
        self.cuboid_size.setEditable(True)
        self.cuboid_size.addItems([f"{mm:g}" for mm in PITCHES_MM])
        self.cuboid_size.setValidator(QDoubleValidator(0.1, 2.0, 3,
                                                       self.cuboid_size))
        self.cuboid_size.setCurrentText(f"{self.state.cuboid_mm:g}")
        self.cuboid_size.setFixedWidth(96)
        self.cuboid_size.setToolTip("0.4 or 0.25 mm, or another typed.")
        self.corner_field = number_field(box, self.state.grid_corner_deg,
                                         (30.0, 150.0), decimals=1, step=0.5)
        self.corner_field.setToolTip(
            "The cuboids' corner at their top left, as cut by hand.")
        fields.addWidget(labeled("Cuboid, mm", self.cuboid_size))
        fields.addWidget(labeled("Corner, °", self.corner_field))
        fields.addStretch(1)
        column.addLayout(fields)
        self.grid_line = muted_label("", box)
        self.grid_line.setWordWrap(True)
        reserve(self.grid_line)
        column.addWidget(self.grid_line)
        row = QHBoxLayout()
        self.find_grid_button = secondary_button("Find grid", box)
        self.find_grid_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.find_grid_button.clicked.connect(self._find_grid)
        self.use_corner_button = secondary_button("Use the corner found", box)
        self.use_corner_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.use_corner_button.setToolTip(
            "The corner angle the cuts give, then the grid found again.")
        self.use_corner_button.clicked.connect(self._use_corner)
        self.clear_grid_button = secondary_button("Clear", box)
        self.clear_grid_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_grid_button.clicked.connect(self._clear_grid)
        row.addWidget(self.find_grid_button)
        row.addWidget(self.use_corner_button)
        row.addWidget(self.clear_grid_button)
        row.addStretch(1)
        column.addLayout(row)
        # Find grid looks at the microscope's picture: said while another
        # camera is shown, its room kept.
        self.grid_hint = muted_label("", box)
        self.grid_hint.setWordWrap(True)
        reserve(self.grid_hint)
        column.addWidget(self.grid_hint)
        return box

    def _plate_card(self) -> QWidget:
        """The plate's stage: the corners, then a well."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Plate", 3, box))
        line = muted_label("Center the plate's corner wells, then try a "
                           "well.", box)
        line.setWordWrap(True)
        column.addWidget(line)
        row = QHBoxLayout()
        self.plate_retract = secondary_button("Retract", box)
        self.plate_retract.setToolTip(
            "The tool straight up to the top it moves at.")
        self.plate_retract.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.plate_retract.clicked.connect(
            lambda: self._run(self.rig.retract, "retracting"))
        row.addWidget(whole(self.plate_retract))
        self.plate_back = secondary_button("Back to Picking", box)
        self.plate_back.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.plate_back.clicked.connect(lambda: self._show_step("picking"))
        row.addWidget(self.plate_back)
        row.addStretch(1)
        column.addLayout(row)
        return box

    def _picking_card(self) -> QWidget:
        """Picking: the cuboid next in the middle of the picture, and while
        paused the calibrations and Manual, then Continue from a well."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Picking", 3, box))
        # Heights is optional, so picking may start with the surfaces as
        # typed: said while it is so, the floors a jog stops at lower.
        self.heights_banner = Banner(HEIGHTS_WORDS, "warn", box)
        self.heights_banner.add_action("Measure heights").clicked.connect(
            lambda _on=False: self._show_step("heights"))
        self.heights_banner.hide()
        column.addWidget(self.heights_banner)
        self.picking_line = muted_label("", box)
        self.picking_line.setWordWrap(True)
        reserve(self.picking_line)
        column.addWidget(self.picking_line)
        self.target_line = muted_label("", box)
        self.target_line.setWordWrap(True)
        column.addWidget(self.target_line)
        self.place_line = muted_label("", box)
        self.place_line.setWordWrap(True)
        column.addWidget(self.place_line)
        self.find_here = secondary_button("Find grid", box)
        self.find_here.clicked.connect(self._find_grid)
        self.skip_button = secondary_button("Skip", box)
        self.skip_button.setToolTip("The next cuboid not picked.")
        self.skip_button.clicked.connect(self._skip_target)
        self.cut_button = secondary_button("Cut", box)
        self.cut_button.setToolTip("Cuts the next cuboid free down to the "
                                   "membrane, then lifts the tool a little.")
        self.cut_button.clicked.connect(self._cut_target)
        self.drag_button = secondary_button("Drag out", box)
        self.drag_button.setToolTip("Drags the cuboid cut to the nearest "
                                    "clear spot up and left.")
        self.drag_button.clicked.connect(self._drag_target)
        self.pick_button = secondary_button("Pick up", box)
        self.pick_button.setToolTip("Aspirates the cuboid dragged out, then "
                                    "checks the picture.")
        self.pick_button.clicked.connect(self._pick_target)
        self.wash_button = secondary_button("Wash", box)
        self.wash_button.setToolTip("Lets the cuboid out over the lower "
                                    "camera, in and out again, then counts "
                                    "the cuboids there.")
        self.wash_button.clicked.connect(self._wash)
        self.deposit_button = secondary_button("Into the well", box)
        self.deposit_button.setToolTip("The cuboid in the tip into the "
                                       "plate's next well, then its photo.")
        self.deposit_button.clicked.connect(self._deposit)
        for button in (self.find_here, self.skip_button, self.cut_button,
                       self.drag_button, self.pick_button, self.wash_button,
                       self.deposit_button):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            column.addWidget(whole(button))
        self.mode_choice = QComboBox(box)
        self.mode_choice.addItems(MODES)
        self.mode_choice.setToolTip(
            "Manual: each step by its button. Confirm: the steps in order, "
            "one a press. Auto: one after another, cuboid after cuboid.")
        self.mode_choice.currentTextChanged.connect(
            lambda _text: self._refresh())
        column.addWidget(labeled("Mode", self.mode_choice))
        self.step_button = primary_button("Pick up again", box)
        self.step_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.step_button.clicked.connect(self._step_pressed)
        # Wide enough for the longest step it names.
        column.addWidget(whole(self.step_button))
        self.mode_line = muted_label("", box)
        self.mode_line.setWordWrap(True)
        reserve(self.mode_line)
        column.addWidget(self.mode_line)
        self.empty_switch = Switch("Mark empty", parent=box)
        self.empty_switch.setToolTip("A click on a cell counts it as empty, "
                                     "or as a cuboid again.")
        column.addWidget(whole(self.empty_switch))
        column.addWidget(muted_label("While paused:", box))
        row = QHBoxLayout()
        self.plate_cal_button = secondary_button("Well-plate calibration",
                                                 box)
        self.plate_cal_button.clicked.connect(
            lambda: self._show_step("plate"))
        self.dish_cal_button = secondary_button("Dish calibration", box)
        self.dish_cal_button.clicked.connect(self._start_move)
        for button in (self.plate_cal_button, self.dish_cal_button):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)
        row.addStretch(1)
        column.addLayout(row)
        row = QHBoxLayout()
        self.manual_button = secondary_button("Manual", box)
        self.manual_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.manual_button.clicked.connect(self._enter_manual)
        row.addWidget(self.manual_button)
        row.addStretch(1)
        self.continue_button = primary_button("Continue", box)
        self.continue_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.continue_button.clicked.connect(self._continue_picking)
        row.addWidget(self.continue_button)
        column.addLayout(row)
        return box

    # The picking actions' settings: (state field, label, span, decimals).
    PICK_FIELDS = (
        ("slice_thickness_mm", "Slice thickness, mm", (0.01, 2.0), 2),
        ("cut_layer_mm", "Layer, mm", (0.01, 0.5), 2),
        ("cut_wiggle_mm", "Wiggle, mm", (0.0, 0.2), 3),
        ("cut_press_mm", "Press under the membrane, mm", (0.0, 0.1), 3),
        ("cut_speed_mm_s", "Cutting speed, mm/s", (0.05, 5.0), 2),
        ("cut_lift_mm", "Lift to drag, mm", (0.0, 1.0), 2),
        ("drag_max_mm", "Drag at most, mm", (0.1, 5.0), 2),
        ("drag_speed_mm_s", "Drag speed, mm/s", (0.05, 5.0), 2),
        ("suction_reach_mm", "Suction reach, mm", (0.0, 5.0), 2),
        ("blade_mm", "Blade length, mm", (0.0, 10.0), 2),
        ("drag_zigzag_mm", "Left and up in turn for, mm", (0.0, 2.0), 2),
        ("drag_zigzag_step_mm", "Each turn, mm", (0.01, 0.5), 2),
        ("pick_volume_ul", "Pick-up volume, µl", (0.1, 50.0), 1),
        ("pick_flow_ul_s", "Pick-up flow, µl/s", (0.1, 300.0), 1),
        ("pick_rise_mm", "Rise slowly to, mm over", (0.0, 20.0), 1),
        ("pick_rise_speed_mm_s", "Slow rise, mm/s", (0.05, 5.0), 2),
        ("pick_retries", "Tries again", (0, 5), 0),
        ("wash_above_mm", "Wash over the bottom, mm", (0.2, 10.0), 2),
        ("wash_volume_ul", "Wash volume, µl", (0.1, 50.0), 1),
        ("wash_flow_ul_s", "Wash flow, µl/s", (0.1, 300.0), 1),
        ("wash_wait_s", "Wash wait, s", (0.0, 30.0), 1),
        ("repick_above_mm", "Pick up again over the bottom, mm", (0.1, 10.0),
         2),
        ("deposit_below_rim_mm", "Into the well under its rim, mm",
         (-5.0, 10.0), 2),
    )

    def _pick_settings_card(self) -> QWidget:
        """The cut's and the drag's numbers, folded until opened; each kept
        as it is typed (Enter or leaving the field)."""
        section = Section("Pick settings", collapsed=True, parent=self)
        grid = QGridLayout()
        self.pick_fields = {}
        for n, (name, text, span, decimals) in enumerate(self.PICK_FIELDS):
            field = number_field(section, getattr(self.state, name), span,
                                 decimals=decimals, step=10 ** -decimals)
            field.editingFinished.connect(
                lambda name=name, field=field: self._keep_pick_field(name,
                                                                     field))
            self.pick_fields[name] = field
            grid.addWidget(labeled(text, field), n // 2, n % 2)
        section.body.layout().addLayout(grid)
        self.pick_section = section
        return section

    def _keep_pick_field(self, name: str, field) -> None:
        value = field.value()
        if isinstance(getattr(self.state, name), int):
            value = round(value)
        if getattr(self.state, name) != value:
            setattr(self.state, name, value)
            self.rig._save()

    def _manual_card(self) -> QWidget:
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Manual", 3, box))
        line = muted_label("Back to Picking checks the microscope's picture: "
                           "moved, the dish is calibrated again.", box)
        line.setWordWrap(True)
        self.manual_line = line
        column.addWidget(line)
        row = QHBoxLayout()
        self.manual_back = primary_button("Back to Picking", box)
        self.manual_back.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.manual_back.clicked.connect(self._leave_manual)
        row.addWidget(self.manual_back)
        row.addStretch(1)
        column.addLayout(row)
        return box

    def _move_page(self) -> QWidget:
        """Moving the dish: its three steps, the first by hand."""
        page = QWidget()
        page.setObjectName("plain")
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(SPACING)
        box = card(page)
        box.setFixedWidth(SIDE_WIDTH)
        inner = box.layout()
        inner.addWidget(heading("Move dish", 3, box))
        self.move_step_lines = []
        for n, words in enumerate(MOVE_STEPS, 1):
            line = muted_label(f"{n}. {words}", box)
            line.setWordWrap(True)
            inner.addWidget(line)
            self.move_step_lines.append(line)
        self.move_line = muted_label("", box)
        self.move_line.setWordWrap(True)
        reserve(self.move_line)
        inner.addWidget(self.move_line)
        self.dish_overview_switch = Switch("Show overview", parent=box)
        self.dish_overview_switch.setToolTip(
            "The upper camera at the overview position, the first overview "
            "over its live picture.")
        self.dish_overview_switch.toggled.connect(
            self._dish_overview_toggled)
        whole(self.dish_overview_switch)
        inner.addWidget(self.dish_overview_switch)
        # Show grid angle as on the Grid card, the same switch's twin.
        self.dish_grid_angle_switch = Switch("Show grid angle", parent=box)
        self.dish_grid_angle_switch.setToolTip(
            "The cuts found on the live microscope against the blade's "
            "angle at the calibration.")
        self.dish_grid_angle_switch.toggled.connect(
            self.grid_angle_switch.setChecked)
        inner.addWidget(whole(self.dish_grid_angle_switch))
        self.dish_grid_angle_line = muted_label("", box)
        self.dish_grid_angle_line.setWordWrap(True)
        reserve(self.dish_grid_angle_line)
        inner.addWidget(self.dish_grid_angle_line)
        row = QHBoxLayout()
        self.dish_opacity, self.dish_opacity_label = self._opacity_row(box,
                                                                       row)
        inner.addLayout(row)
        row = QHBoxLayout()
        self.finish_move = primary_button("Finish moving", box)
        self.finish_move.clicked.connect(self._finish_move)
        self.cancel_move = secondary_button("Cancel", box)
        self.cancel_move.clicked.connect(self._cancel_move)
        for button in (self.finish_move, self.cancel_move):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)
        row.addStretch(1)
        inner.addLayout(row)
        column.addWidget(box)
        column.addStretch(1)
        return page

    def _opacity_row(self, box: QWidget, row: QHBoxLayout):
        """A slider of the overview's opacity over the live upper picture
        and its percent, one value for the Slice and Dish pages."""
        slider = QSlider(Qt.Orientation.Horizontal, box)
        slider.setRange(0, 100)
        slider.setValue(OVERVIEW_OPACITY)
        slider.setMinimumWidth(160)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setToolTip(
            "The overview over the live upper picture, in percent.")
        slider.valueChanged.connect(self._opacity_changed)
        label = QLabel(f"{OVERVIEW_OPACITY}%", box)
        label.setMinimumWidth(label.fontMetrics().horizontalAdvance("100%")
                              + 4)
        row.addWidget(slider, 1)
        row.addWidget(label)
        self._opacity_sliders = [*getattr(self, "_opacity_sliders", ()),
                                 (slider, label)]
        return slider, label

    def _overview_card(self) -> QWidget:
        """The slice seen whole from above (`overview`): the upper camera's
        pose over the microscope, the microscope's field matched in its
        picture once, and the slice's overviews, the first before water."""
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Overview", 3, box))
        names = QHBoxLayout()
        self.slice_fields = {}
        for key, title in (("slice_name", "Slice"),
                           ("slice_before", "Before it"),
                           ("slice_after", "After it")):
            field = QLineEdit(getattr(self.state, key), box)
            field.setFixedWidth(96)
            field.editingFinished.connect(self._keep_slice_names)
            names.addWidget(labeled(title, field))
            self.slice_fields[key] = field
        self.slice_fields["slice_name"].setToolTip(
            "This slice's name, kept with its cuboids.")
        self.slice_fields["slice_before"].setToolTip(
            "The slice cut before it in the stack, if any.")
        self.slice_fields["slice_after"].setToolTip(
            "The slice cut after it in the stack, if any.")
        names.addStretch(1)
        column.addLayout(names)
        self.overview_pose_line = muted_label("", box)
        self.overview_pose_line.setWordWrap(True)
        column.addWidget(self.overview_pose_line)
        fields = QHBoxLayout()
        self.dish_height = number_field(box, self.state.dish_height_mm,
                                        (1.0, 60.0), decimals=1, step=0.5)
        self.dish_height.setToolTip(
            "The dish's wall over the microscope's surface. The tool's end "
            "stays above it at the overview position.")
        fields.addWidget(labeled("Dish height, mm", self.dish_height))
        fields.addStretch(1)
        column.addLayout(fields)
        row = QHBoxLayout()
        self.overview_save = secondary_button("Save position", box)
        self.overview_save.setToolTip("Where the upper camera sees the whole "
                                      "dish.")
        self.overview_save.clicked.connect(self._save_overview_pose)
        self.overview_go = secondary_button("Go there", box)
        self.overview_go.clicked.connect(
            lambda: self._run(self.rig.to_overview_pose,
                              "going to the overview position"))
        for button in (self.overview_save, self.overview_go):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)
        row.addStretch(1)
        column.addLayout(row)
        self.match_line = muted_label("", box)
        self.match_line.setWordWrap(True)
        column.addWidget(self.match_line)
        self.slice_line = muted_label("", box)
        self.slice_line.setWordWrap(True)
        reserve(self.slice_line)
        column.addWidget(self.slice_line)
        self.take_overview = secondary_button("Take first overview", box)
        self.take_overview.setToolTip(
            "The upper camera's picture of the dish, before water: what the "
            "slice's names go by.")
        self.take_overview.clicked.connect(self._take_overview)
        self.retake_overview = secondary_button("Retake overview", box)
        self.retake_overview.setToolTip(
            "The first overview taken again, the dish not moved: its names "
            "and match kept.")
        self.retake_overview.clicked.connect(
            lambda: self._take_overview(retake=True))
        self.match_button = secondary_button("Match the microscope", box)
        self.match_button.setToolTip(
            "Where the microscope's picture lies in the first overview: "
            "once, on a dry slice.")
        self.match_button.clicked.connect(self._match_microscope)
        for button in (self.take_overview, self.retake_overview,
                       self.match_button):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            column.addWidget(whole(button))
        self.overview_switch = Switch("Show overview", parent=box)
        self.overview_switch.toggled.connect(self._overview_toggled)
        whole(self.overview_switch)
        column.addWidget(self.overview_switch)
        row = QHBoxLayout()
        self.overview_opacity, self.opacity_label = self._opacity_row(box,
                                                                      row)
        column.addLayout(row)
        self.new_slice_button = secondary_button("New slice", box)
        self.new_slice_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.new_slice_button.clicked.connect(self._new_slice)
        column.addWidget(whole(self.new_slice_button))
        return box

    def _liquid_card(self) -> QWidget:
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Liquid", 3, box))
        fields = QHBoxLayout()
        self.volume = number_field(box, self.state.volume_ul, (0.1, 300.0),
                                   decimals=1, step=1.0)
        self.flow = number_field(box, self.state.flow_rate, (1.0, 600.0),
                                 decimals=1, step=1.0)
        fields.addWidget(labeled("Volume, µl", self.volume))
        fields.addWidget(labeled("Flow rate, µl/s", self.flow))
        fields.addStretch(1)
        column.addLayout(fields)
        aspirate = key_actions.key_text(self.bindings, "aspirate")
        dispense = key_actions.key_text(self.bindings, "dispense")
        self.aspirate_button = secondary_button(f"Aspirate ({aspirate})", box)
        self.dispense_button = secondary_button(f"Dispense ({dispense})", box)
        self.blow_button = secondary_button("Blow out (B)", box)
        self.return_button = secondary_button("Return (R)", box)
        self.aspirate_button.clicked.connect(self._aspirate)
        self.dispense_button.clicked.connect(self._dispense)
        self.blow_button.clicked.connect(self._blow_out)
        self.return_button.clicked.connect(self._return)
        for pair in ((self.aspirate_button, self.dispense_button),
                     (self.blow_button, self.return_button)):
            row = QHBoxLayout()
            for button in pair:
                button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                row.addWidget(button)
            column.addLayout(row)
        return box

    def _well_card(self) -> QWidget:
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Well", 3, box))
        self.wells = WellPicker("accent", 380, box)
        self.wells.changed.connect(self._show_alignment)
        column.addWidget(self.wells)
        # The plate as put down (`plate`): its two corner wells centered.
        self.align_line = muted_label("", box)
        self.align_line.setWordWrap(True)
        column.addWidget(self.align_line)
        corners = QGridLayout()
        self.corner_go, self.corner_mark = [], []
        for which in (0, 1):
            go = secondary_button("", box)
            go.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            go.clicked.connect(lambda _on, w=which: self._to_corner(w))
            mark = secondary_button("", box)
            mark.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            mark.clicked.connect(lambda _on, w=which: self._mark_corner(w))
            corners.addWidget(go, which, 0)
            corners.addWidget(mark, which, 1)
            self.corner_go.append(go)
            self.corner_mark.append(mark)
        column.addLayout(corners)
        offsets = QHBoxLayout()
        self.offsets = [number_field(box, value, (-50.0, 100.0), step=0.1)
                        for value in self.state.well_offset]
        for name, field in zip(("X", "Y", "Z over the rim"), self.offsets):
            offsets.addWidget(labeled(f"{name}, mm", field))
        self.offsets[0].setToolTip("Added to the drawing's corner well, to "
                                   "find it.")
        self.offsets[1].setToolTip("Added to the drawing's corner well, to "
                                   "find it.")
        self.offsets[2].setToolTip("Tip go to well's height over the rim, "
                                   "as the corners were centered.")
        offsets.addStretch(1)
        column.addLayout(offsets)
        holder = QHBoxLayout()
        self.holder_line = muted_label("", box)
        self.holder_line.setWordWrap(True)
        holder.addWidget(self.holder_line, 1)
        self.use_holder = secondary_button("Use the holder", box)
        self.use_holder.setToolTip("X and Y that put the holder's middle over "
                                   "the well.")
        self.use_holder.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.use_holder.clicked.connect(self._use_holder)
        holder.addWidget(self.use_holder)
        # Not shown: A1 centered learns the well offset's X and Y.
        self.holder_line.setVisible(False)
        self.use_holder.setVisible(False)
        column.addLayout(holder)
        # Where the upper camera looks from the holder, for the wells'
        # photos: A1 jogged into the middle of the upper camera's picture.
        upper = QHBoxLayout()
        self.upper_offset_line = muted_label("", box)
        self.upper_offset_line.setWordWrap(True)
        upper.addWidget(self.upper_offset_line, 1)
        self.upper_offset_button = secondary_button("Upper camera on A1", box)
        self.upper_offset_button.setToolTip(
            "Saves where the upper camera looks: A1 in the middle of its "
            "picture.")
        self.upper_offset_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.upper_offset_button.clicked.connect(self._mark_upper_offset)
        upper.addWidget(self.upper_offset_button)
        column.addLayout(upper)
        self.replaced_button = secondary_button("Plate replaced…", box)
        self.replaced_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.replaced_button.clicked.connect(self._plate_replaced)
        column.addWidget(whole(self.replaced_button))
        row = QHBoxLayout()
        self.well_button = secondary_button("Tip go to well (G)", box)
        self.well_button.setToolTip("The tool over the chosen well, as the "
                                    "plate lies.")
        self.well_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        whole(self.well_button)
        self.well_button.clicked.connect(self._go_to_well)
        row.addWidget(self.well_button, 1)
        self.camera_well_button = secondary_button("Camera go to well", box)
        self.camera_well_button.setToolTip(
            "The upper camera over the chosen well, as the plate lies.")
        self.camera_well_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        whole(self.camera_well_button)
        self.camera_well_button.clicked.connect(self._camera_to_well)
        row.addWidget(self.camera_well_button, 1)
        column.addLayout(row)
        return box

    def _frames_card(self) -> QWidget:
        box = card(self)
        column = box.layout()
        column.addWidget(heading("Frames", 3, box))
        self.folder_line = muted_label("", box)
        self.folder_line.setWordWrap(True)
        column.addWidget(self.folder_line)
        self.folder_button = secondary_button("Choose folder", box)
        self.folder_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.folder_button.clicked.connect(self._choose_folder)
        column.addWidget(self.folder_button)
        self._show_folder()
        self.frame_button = secondary_button("Save frame (S)", box)
        self.frame_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.frame_button.clicked.connect(self._save_frame)
        column.addWidget(self.frame_button)
        return box

    # -- jobs ----------------------------------------------------------------

    def tell(self, text: str) -> None:
        show_toast(self, text)

    def refuse(self, text: str) -> None:
        # Into the log too: what the operator was told is what is asked
        # about afterwards.
        log.info("refused: %s", text)
        show_toast(self, text, refusal=True)

    def _run(self, fn, what: str, *, run: bool = False, then=None,
             **kwargs) -> bool:
        """`fn` on a worker under the lease, or a refusal."""
        if not self.rig.ready:
            self.refuse("Connect the robot first.")
            return False
        lease = self.rig.lease.claim(what, run=run)
        if lease is None:
            self.refuse(self.rig.lease.refusal)
            return False
        worker = Worker(fn, lease=lease, what=what, **kwargs)
        worker.finished.connect(self._job_done)
        worker.failed.connect(self._job_failed)
        # A failure's traceback, and anything the job says, into the log.
        worker.message.connect(lambda text: log.info("%s: %s", what, text))
        self._worker = worker
        self._then = then
        self._stopped = False
        log.info("start: %s", what)
        worker.start()
        self._refresh()
        return True

    def _job_ended(self) -> None:
        self._worker = None
        self._then = None
        api = self.rig.api
        if api is not None:
            api.hold.clear()

    def _job_done(self, result) -> None:
        if self._stopped:
            # Ended as the robot stopped: what follows from it does not.
            self._stopped = False
            self._job_ended()
            self.refuse(STOPPED)
            self._refresh()
            return
        then = self._then
        self._job_ended()
        if isinstance(result, Reached):
            self._pose = tuple(result.pose)
            if result.said:
                self.tell(result.said)
        if then is not None:
            then(result)
        self._refresh()

    def _job_failed(self, reason: str) -> None:
        error = getattr(self._worker, "error", None)
        if self._stopped:
            reason = STOPPED
            self._stopped = False
        elif isinstance(error, requests.ReadTimeout):
            reason = ROBOT_SLOW
        log.warning("failed: %s: %s", getattr(self._worker, "what", ""),
                    reason)
        self._job_ended()
        self._halt()
        self._target = None
        if self._moving == "upper":
            self._move_failed(reason)
            self._read_pose()
            return
        if self._moving == "rise":
            self._end_move()
        if isinstance(error, NeedsHand):
            self._ask_by_hand(reason)
        else:
            self.refuse(reason)
        self._read_pose()
        self._refresh()

    def _read_pose(self) -> None:
        """Where the robot is. A read: no lease, and no job to fail."""
        if not self.rig.ready or self._reading is not None:
            return
        worker = Worker(self.rig.pose, background=True, what="reading the pose")
        worker.finished.connect(self._pose_read)
        worker.failed.connect(self._pose_not_read)
        self._reading = worker
        worker.start()

    def _pose_read(self, pose) -> None:
        self._reading = None
        self._pose = tuple(pose)
        self._refresh()

    def _pose_not_read(self, reason: str) -> None:
        self._reading = None
        log.warning("the pose could not be read: %s", reason)

    def _stop(self) -> None:
        """STOP and Esc: the robot stopped at once, in the middle of what
        it does (`Rig.stop_now`), the job told to end and no command sent
        after it (the hold). The robot session ends with it: Home goes on.
        The stop is sent on a thread of its own, so a job waiting on the
        robot does not hold it."""
        worker = self._worker
        if worker is None or self._stopping is not None:
            return
        self._stopped = True
        api = self.rig.api
        if api is not None:
            api.hold.set()
        worker.request_cancel()
        log.warning("stop pressed during: %s", worker.what)
        stopper = Worker(self.rig.stop_now, background=True,
                         what="stopping the robot")
        stopper.finished.connect(self._stop_sent)
        stopper.failed.connect(lambda _reason: self._stop_sent(False))
        self._stopping = stopper
        stopper.start()
        self.refuse("Stopping…")

    def _stop_sent(self, taken: bool) -> None:
        self._stopping = None
        if not taken:
            self.refuse(STOP_NOT_TAKEN)
        elif self._worker is None:
            self.refuse(STOPPED)
        self._look()

    # -- the robot -----------------------------------------------------------

    def _look(self) -> None:
        if self._looking is not None or self.rig.lease.busy:
            return
        worker = Worker(self.rig.look, background=True, what="looking")
        worker.finished.connect(self._looked)
        worker.failed.connect(self._no_answer)
        self._looking = worker
        worker.start()

    def _looked(self, word: str) -> None:
        self._looking = None
        was_ready = bool(self._pose)
        self._robot_word = ("Connected." if word == "ready"
                            else "Robot needs to home.")
        if word == "ready" and not was_ready:
            self._read_pose()
        elif word != "ready":
            self._pose = None
        self._refresh()

    def _no_answer(self, _reason: str) -> None:
        self._looking = None
        if self.rig.lease.busy:
            return
        self._robot_word = "Connecting to the robot…"
        self.rig.forget()
        self.rig.lights = None
        self._pose = None
        self._refresh()

    def _save_address(self) -> None:
        """The address typed, into settings.json, shared with the main
        program (`address`); the robot looked at there at once."""
        self.address_field.clearFocus()
        try:
            host, port = address.parse(self.address_field.text())
            self.rig.set_address(host, port)
            address.save(host, port)
        except (ValueError, SliceRefused, OSError) as exc:
            self.refuse(str(exc))
            return
        self.address_field.setText(address.shown(host, port))
        self._robot_word = "Connecting to the robot…"
        self._pose = None
        self.tell("Address saved.")
        self._look()
        self._refresh()

    def _home(self) -> None:
        answer = QMessageBox.question(
            self, "Home and connect?",
            "The robot will move to its home position. Keep hands out of "
            "the robot. A new robot session forgets a tip that is on.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.rig.api is None:
            self.refuse("The robot does not answer.")
            return
        lease = self.rig.lease.claim("homing", run=True)
        if lease is None:
            self.refuse(self.rig.lease.refusal)
            return
        self._robot_word = "Homing…"
        worker = Worker(self.rig.new_session, lease=lease, what="homing")
        worker.finished.connect(self._homed)
        worker.failed.connect(self._job_failed)
        self._worker = worker
        worker.start()
        self._refresh()

    def _homed(self, result) -> None:
        self._robot_word = "Connected."
        self._job_done(result)

    def _toggle_lights(self) -> None:
        worker = Worker(self.rig.toggle_lights, background=True,
                        what="switching the lights")
        worker.finished.connect(self._lights_done)
        worker.failed.connect(self._lights_failed)
        self._lighting = worker
        worker.start()
        self._refresh()

    def _lights_done(self, _result=None) -> None:
        self._lighting = None
        self._refresh()

    def _lights_failed(self, reason: str) -> None:
        self.refuse(reason)
        self._lights_done()

    # -- deck and tip --------------------------------------------------------

    def _slot_clicked(self, slot: int) -> None:
        if not self.rig.ready:
            self.refuse("Connect the robot first.")
            return
        if slot == 12:
            self.refuse("Slot 12 is the trash.")
            return
        dialog = _SlotDialog(slot, slice_deck.contents(self.state, slot),
                             slot in self.state.platform_slots, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        chosen, platform = dialog.chosen, dialog.platform.isChecked()
        # The page worked on stays shown when it becomes done: the lower
        # camera may still be to place.
        self._step_chosen = True
        self._run(lambda: self.rig.set_slot(slot, chosen, platform),
                  "setting the slot")

    def _save_heights(self) -> None:
        platform = self.platform_height.value()
        surfaces = [self.surface_fields[device].value()
                    for device in slice_deck.DEVICES]
        for field in (self.platform_height, *self.surface_fields.values()):
            field.clearFocus()
        self._step_chosen = True
        self._run(lambda: self.rig.set_heights(platform, *surfaces),
                  "saving the heights",
                  then=lambda _r: self.tell("Heights saved."))

    def _manual_tip(self) -> None:
        """Asked first: the robot is told a tip is on, and the head moves."""
        length = self.tip_length.value()
        self.tip_length.clearFocus()
        answer = QMessageBox.question(
            self, "Is the manual tip on?",
            f"Put the manual tip on the pipette by hand first. The head goes "
            f"straight up, and the robot is told a tip of {length:.2f} mm is "
            f"on.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._run(lambda: self.rig.register_manual_tip(length),
                  "registering the manual tip")

    # -- liquid --------------------------------------------------------------

    def _keep_fields(self) -> None:
        state = self.state
        state.volume_ul = self.volume.value()
        state.flow_rate = self.flow.value()
        state.well_offset = tuple(f.value() for f in self.offsets)
        state.manual_tip_length_mm = self.tip_length.value()
        try:
            size = float(self.cuboid_size.currentText())
        except ValueError:
            size = state.cuboid_mm
        state.cuboid_mm = min(2.0, max(0.1, size))
        self.cuboid_size.setCurrentText(f"{state.cuboid_mm:g}")
        state.grid_corner_deg = self.corner_field.value()
        state.dish_height_mm = self.dish_height.value()

    def _aspirate(self) -> None:
        self._keep_fields()
        self._run(lambda: self.rig.aspirate(self.state.volume_ul,
                                            self.state.flow_rate),
                  "aspirating")

    def _dispense(self) -> None:
        self._keep_fields()
        self._run(lambda: self.rig.dispense(self.state.volume_ul,
                                            self.state.flow_rate),
                  "dispensing", then=self._dispensed)

    def _blow_out(self) -> None:
        self._run(self.rig.blow_out, "blowing out")

    def _return(self) -> None:
        self._run(self.rig.return_up, "returning")

    def _to_sample(self) -> None:
        self._run(self.rig.to_sample, "going to the sample")

    def _go_to_well(self) -> None:
        self._keep_fields()
        chosen = self.wells.chosen()
        if chosen is None or not chosen[3]:
            self.refuse("Choose a well.")
            return
        slot, _labware_id, definition, well = chosen
        above = self.state.well_offset[2]
        self._at_well = None
        self._run(lambda: self.rig.to_aligned_well(int(slot), definition,
                                                   well, above),
                  "going to the well",
                  then=lambda r: self._reached_well(slot, well, r))

    def _camera_to_well(self) -> None:
        """The upper camera over the chosen well, as for a well's photo
        (`Rig.to_photo`), and the upper camera shown."""
        chosen = self.wells.chosen()
        if chosen is None or not chosen[3]:
            self.refuse("Choose a well.")
            return
        slot, _labware_id, definition, well = chosen
        self._run(lambda: self.rig.to_photo(int(slot), definition, well),
                  "moving the upper camera to the well",
                  then=lambda _r: self._show_role("upper")
                  if self.shown != "upper" else None)

    def _reached_well(self, slot, well: str, result) -> None:
        self._at_well = (str(slot), well, *result.pose[:2])

    def _chosen_plate(self):
        """(slot, labware id, definition), or None and said."""
        chosen = self.wells.chosen()
        if chosen is None:
            self.refuse("Put a plate on the deck first.")
            return None
        return chosen[:3]

    def _to_corner(self, which: int) -> None:
        chosen = self._chosen_plate()
        if chosen is None:
            return
        self._keep_fields()
        _slot, labware_id, definition = chosen
        offset = self.state.well_offset[:2]
        self._run(lambda: self.rig.to_corner(labware_id, definition, which,
                                             offset),
                  "going to the corner well")

    def _mark_corner(self, which: int) -> None:
        chosen = self._chosen_plate()
        if chosen is None:
            return
        slot, _labware_id, definition = chosen
        self._keep_fields()
        self._run(lambda: self.rig.mark_corner(int(slot), definition, which),
                  "aligning the plate", then=lambda _r: self._show_offset())

    def _show_offset(self) -> None:
        """The well offset's fields as the rig has it: A1 centered learns
        its X and Y."""
        for field, value in zip(self.offsets, self.state.well_offset):
            field.setValue(value)

    def _mark_upper_offset(self) -> None:
        chosen = self._chosen_plate()
        if chosen is None:
            return
        slot, _labware_id, definition = chosen
        first = plate.corners(definition)[0]
        self._run(lambda: self.rig.mark_upper_offset(int(slot), definition,
                                                     first),
                  "saving the upper camera's offset")

    def _upper_offset_words(self) -> str:
        offset = self.state.upper_offset_mm
        if offset is None:
            return "Upper camera: not set."
        return (f"Upper camera at X {offset[0]:+.2f}, Y {offset[1]:+.2f} mm "
                f"from the holder.")

    def _plate_replaced(self) -> None:
        """The plate put down again: asked which well to go on from, the
        next one by default, A1 after a full plate."""
        chosen = self._chosen_plate()
        if chosen is None:
            return
        slot, _labware_id, definition = chosen
        held = self.rig.placement(int(slot), definition)
        wells = list(definition.wells)
        start = (wells[0] if held.full or held.next_well not in wells
                 else held.next_well)
        well, ok = QInputDialog.getItem(
            self, "Plate replaced", "Fill from:", wells, wells.index(start),
            False)
        if not ok:
            return
        try:
            self.rig.replace_plate(int(slot), definition, well)
        except SliceRefused as exc:
            self.refuse(str(exc))
            return
        self._at_well = None
        self.wells.choose(slot, well)
        self.tell(f"Center {' and '.join(plate.corners(definition))} again. "
                  f"Filling goes on from {well}.")
        self._refresh()

    def _dispensed(self, _result) -> None:
        """A Dispense where Tip go to well left the tool fills that well:
        the next is chosen."""
        at, self._at_well = self._at_well, None
        if at is None or self._pose is None:
            return
        slot, well, x, y = at
        if math.hypot(self._pose[0] - x, self._pose[1] - y) > AT_WELL_MM:
            return
        held = next((definition for at_slot, _entry, definition
                     in self.rig.plates() if str(at_slot) == slot), None)
        if held is None:
            return
        said = self.rig.well_filled(int(slot), held, well)
        if said:
            self.tell(said)
            following = self.rig.placement(int(slot), held).next_well
            if following is not None:
                self.wells.choose(slot, following)

    def _show_alignment(self) -> None:
        rig = self.rig
        free = rig.ready and not rig.lease.busy
        tip_on = rig.tip.attached is True
        chosen = self.wells.chosen()
        definition = chosen[2] if chosen is not None else None
        names = (plate.corners(definition) if definition is not None
                 else ("A1", "H12"))
        fit = None
        if definition is None:
            self.align_line.setText("No plate on the deck.")
        else:
            slot = int(chosen[0])
            held = self.rig.placement(slot, definition)
            fit = self.rig.plate_fit(slot, definition)
            if held.full:
                words = "Full. Replace the plate."
            elif fit is None:
                done = [name for name, pose in zip(
                    names, (held.first_pose, held.last_pose)) if pose]
                words = ("Not aligned: center the holder over "
                         f"{names[0]} and {names[1]}." if not done else
                         f"{done[0]} centered. Center the other one.")
            else:
                words = (f"Aligned {surface.ago(held.measured_at)} · turned "
                         f"{fit.turn_deg:+.2f}°")
            if not held.full and held.next_well:
                words += f" · next well {held.next_well}"
            self.align_line.setText(words)
            filled = (definition.wells[:definition.wells.index(held.next_well)]
                      if held.next_well in definition.wells
                      else list(definition.wells) if held.full else [])
            self.wells.set_marked(chosen[0], filled, COLORS["planned"])
        movable = free and tip_on and definition is not None
        for which, name in enumerate(names):
            self.corner_go[which].setText(f"Tool to {name}")
            self.corner_mark[which].setText(f"{name} centered")
            self.corner_go[which].setEnabled(movable)
            self.corner_mark[which].setEnabled(movable)
        self.replaced_button.setEnabled(definition is not None)
        self.upper_offset_button.setText(f"Upper camera on {names[0]}")
        self.upper_offset_button.setEnabled(
            free and fit is not None and self.camera is not None
            and self.role == "upper")
        self.upper_offset_line.setText(self._upper_offset_words())
        self.well_button.setEnabled(movable and fit is not None
                                    and not held.full)
        self.camera_well_button.setEnabled(
            free and definition is not None and fit is not None
            and self.state.upper_offset_mm is not None)

    def _use_holder(self) -> None:
        holder = tool.points(self.state).holder
        if holder is None:
            return
        x, y = tool.well_offset(holder)
        self.offsets[0].setValue(x)
        self.offsets[1].setValue(y)
        self._keep_fields()
        self.rig._save()
        self.tell(f"Well offset X {x:.2f}  Y {y:.2f}.")

    # -- the picture ---------------------------------------------------------

    def _microscope_shown(self) -> bool:
        return self.camera is not None and self.role == "microscope"

    def _size(self) -> tuple[int, int]:
        """The microscope's mode: the camera's while it is shown."""
        return (tuple(self.camera.resolution) if self._microscope_shown()
                else RESOLUTION)

    def _microscope_map(self):
        """The map of the microscope chosen, whichever camera is shown."""
        return self.rig.pixel_map(self.state.device, self._size())

    def _picture_clicked(self, u: float, v: float) -> None:
        if self.step == "picking" and self.empty_switch.isChecked():
            self._mark_empty(u, v)
            return
        self.setFocus()
        if not self._microscope_shown():
            return
        device, size = self.device, self._size()
        if self._run(lambda: self.rig.to_pixel(device, size, u, v),
                     "moving the tool"):
            self._target = (u, v)

    def _calibrate(self) -> None:
        """Calibrate the camera shown: the microscope, or the lower camera
        at the washing plate's bottom (its points farther apart: it sees
        more of the deck a pixel)."""
        lower = self.camera is not None and self.role == "lower"
        if not self._microscope_shown() and not lower:
            self.refuse("Show the microscope or the lower camera first.")
            return
        self._target = None
        self._run(self.rig.calibrate, "calibrating", run=True,
                  camera=self.camera, device=self.device,
                  spacing_mm=(LOWER_SPACING_MM if lower
                              else calibration.SPACING_MM),
                  which="lower" if lower else "microscope")

    def _find_focus(self) -> None:
        if not self._microscope_shown():
            self.refuse("Show the microscope first.")
            return
        self._target = None
        self._run(self.rig.focus, "finding the focus", run=True,
                  camera=self.camera)

    def _save_frame(self) -> None:
        ok, frame = self.camera.read() if self.camera else (False, None)
        if not ok:
            self.refuse("No picture to save.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        where = ""
        if self._pose is not None:
            where = "_X{:.2f}_Y{:.2f}_Z{:.2f}".format(*self._pose)
        folder = self._frames_folder()
        word = FRAME_WORDS.get(self.role, "frame")
        path = folder / f"{word}_{stamp}{where}.png"
        frame = frame.copy()

        def write():
            folder.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".png", frame)
            if not ok:
                raise OSError("the frame could not be encoded")
            path.write_bytes(data.tobytes())
            return path.name

        worker = Worker(write, background=True, what="saving a frame")
        worker.finished.connect(self._frame_saved)
        worker.failed.connect(self.refuse)
        self._saving = worker
        worker.start()

    def _frame_saved(self, name: str) -> None:
        self.tell(f"Saved {name}")

    def _frames_folder(self) -> Path:
        """The folder chosen. A name from before the choice was one is under
        the images folder, as it was."""
        return paths.images_dir() / (self.state.folder or DEFAULT_FOLDER)

    def _show_folder(self) -> None:
        self.folder_line.setText(str(self._frames_folder()))

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Choose a folder", str(self._frames_folder()))
        if folder:
            self.state.folder = folder
            self.rig._save()
            self._show_folder()

    # -- the cameras ---------------------------------------------------------

    def _chosen_devices(self) -> dict:
        return {role: cameras.device_of(self.state, role) for role in ROLES}

    def _fill_devices(self) -> None:
        """The attached devices in each camera's Select. A camera not chosen
        yet is the device named for it, when one is attached: the
        microscope's "Digital Microscope", and each mock device its own."""
        names = (list(MOCK_DEVICES.values()) if self.rig.mock
                 else [d.name for d in devices.list_devices()])
        defaults = (MOCK_DEVICES if self.rig.mock
                    else {"microscope": "Digital Microscope"})
        chosen = self._chosen_devices()
        for role in ROLES:
            if chosen[role] is None and defaults.get(role) in names:
                cameras.set_devices(self.state, cameras.assign(
                    self._chosen_devices(), role, defaults[role]))
        for chooser in self.devices.values():
            chooser.clear()
            chooser.addItems(names)
        self._show_choices()
        self._open_shown()

    def _show_choices(self) -> None:
        for role, chooser in self.devices.items():
            chooser.setCurrentIndex(chooser.findText(
                cameras.device_of(self.state, role) or ""))

    def _device_chosen(self, role: str) -> None:
        """`role`'s device chosen. The camera that had that device gets
        `role`'s old one (`cameras.assign`)."""
        name = self.devices[role].currentText()
        if self.rig.lease.holding_run:
            self.refuse("Robot busy.")
            self._show_choices()
            return
        changed = cameras.assign(self._chosen_devices(), role, name)
        if not changed:
            return
        cameras.set_devices(self.state, changed)
        self.rig._save()
        self._show_choices()
        if self.shown in changed:
            self._open_shown()

    def _show_rotations(self) -> None:
        for role, turn in self.rotations.items():
            turn.setCurrentIndex(turn.findData(
                cameras.rotation_of(self.state, role)))

    def _rotation_chosen(self, role: str) -> None:
        """`role`'s frames turned as chosen, its camera opened again if
        shown. A map made on the old rotation is forgotten
        (`cameras.set_rotation`)."""
        degrees = self.rotations[role].currentData()
        if self.rig.lease.holding_run:
            self.refuse("Robot busy.")
            self._show_rotations()
            return
        try:
            said = cameras.set_rotation(self.state, role, degrees)
        except SliceRefused as refused:
            self.refuse(str(refused))
            self._show_rotations()
            return
        self.rig._save()
        log.info("%s camera rotated %d degrees", NAMES[role], degrees)
        if said:
            self.tell(said)
        if role == self.shown:
            # Opened again, so the frames come turned the new way.
            self.device = None
            self._open_shown()
        self._refresh()

    def _show_role(self, role: str) -> None:
        """The buttons over the picture: `role`'s camera on screen."""
        if role == self.shown:
            return
        if self.rig.lease.holding_run:
            self.refuse("Robot busy.")
            self._refresh()
            return
        self.shown = self.state.shown = role
        self.rig._save()
        self.overview_switch.setChecked(False)
        self._open_shown()

    def _open_shown(self) -> None:
        """Open the shown camera on its device, closing the one open. While
        one opens, the next is opened once it has (`_camera_open`)."""
        if self._opening is not None:
            return
        role = self.shown
        name = cameras.device_of(self.state, role)
        if (self.camera is not None and role == self.role
                and name == self.device):
            return
        old, self.camera = self.camera, None
        self.view.set_camera(None)
        self.device = self.role = None
        self._target = None
        self._show_mouse_help(role)
        if name is None:
            if old is not None:
                old.close()
            self.refuse(f"Choose the {NAMES[role].lower()} camera's device.")
            self._refresh()
            return
        mock, robot = self.rig.mock, self.rig.api
        degrees = cameras.rotation_of(self.state, role)

        def opened():
            if old is not None:
                old.close()
            camera = (open_mock_camera(role, name, robot) if mock
                      else cameras.open_camera(role, name))
            return role, name, cameras.rotated(camera, degrees)

        worker = Worker(opened, background=True, what="opening the camera")
        worker.finished.connect(self._camera_open)
        worker.failed.connect(self._camera_failed)
        self._opening = worker
        self._opening_for = (role, name)
        worker.start()
        self._refresh()

    def _camera_open(self, opened: tuple) -> None:
        self._opening = None
        role, name, camera = opened
        self.camera, self.device, self.role = camera, name, role
        self.view.set_camera(camera)
        if self._blend_wanted and role == "upper":
            self._apply_blend()
        # Another camera, or another rotation, chosen while this one opened.
        if (role != self.shown
                or name != cameras.device_of(self.state, self.shown)):
            self._open_shown()
            return
        if getattr(camera, "degrees", 0) != cameras.rotation_of(self.state,
                                                                  role):
            self.device = None
            self._open_shown()
            return
        self._move_on()
        self._check_after_manual()
        self._count_washed()
        self._photograph_well()
        if self._phase_due:
            self._phase_due = False
            QTimer.singleShot(0, self._do_phase)
        self._refresh()

    def _camera_failed(self, reason: str) -> None:
        self._opening = None
        if self._moving in ("upper", "micro"):
            self._move_failed(reason)
            return
        self.refuse(reason)
        # A choice made meanwhile is opened; the one that failed is not
        # tried again by itself.
        if self._opening_for != (self.shown, cameras.device_of(
                self.state, self.shown)):
            self._open_shown()
            return
        self._refresh()

    def _show_mouse_help(self, role: str) -> None:
        self.view.set_mouse_help(MOUSE_HELP if role == "microscope"
                                 else LOWER_HELP if role == "lower"
                                 else LOOK_HELP)

    # -- keys ----------------------------------------------------------------

    def _key_lines(self) -> list[str]:
        moved = [f"{key_actions.key_text(self.bindings, action)}   {what}"
                 for action, what in (("aspirate", "Aspirate"),
                                      ("dispense", "Dispense"))]
        own = [f"{key}   {what}" for key, what, _slot in OWN_KEYS]
        return [*moved, *own, "Esc   Stop"]

    def _bind(self, sequence, slot) -> None:
        shortcut = QShortcut(sequence, self)
        shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        shortcut.activated.connect(lambda: self._key(slot))

    def _bind_keys(self) -> None:
        for axis, sign, action in (("x", -1, "x-"), ("x", 1, "x+"),
                                   ("y", 1, "y+"), ("y", -1, "y-"),
                                   ("z", 1, "z+"), ("z", -1, "z-")):
            for sequence in key_actions.sequences(self.bindings, action):
                self._bind(sequence, lambda a=axis, s=sign: self._jog(a, s))
        for action, slot in (("step_up", lambda: self.pad.step_by(1)),
                             ("step_down", lambda: self.pad.step_by(-1)),
                             ("undo", self._undo),
                             ("help", self.pad.keys.toggle),
                             ("aspirate", self._aspirate),
                             ("dispense", self._dispense)):
            for sequence in key_actions.sequences(self.bindings, action):
                self._bind(sequence, slot)
        for key, _what, name in OWN_KEYS:
            self._bind(QKeySequence(key), getattr(self, name))
        stop = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        stop.setContext(Qt.ShortcutContext.WindowShortcut)
        stop.activated.connect(self._escape)

    def _typing(self) -> bool:
        focused = QApplication.focusWidget()
        return isinstance(focused, (QLineEdit, QAbstractSpinBox))

    def _key(self, slot) -> None:
        if not self._typing():
            slot()

    def _escape(self) -> None:
        if self._typing():
            QApplication.focusWidget().clearFocus()
        self._stop()

    def eventFilter(self, watched, event) -> bool:
        """While a field has the keyboard: Enter in it, after it has taken
        the number, or a press anywhere in this window but a field, takes
        the keyboard off it. Nothing is taken from anyone."""
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            if (isinstance(watched, QWidget) and self._typing()
                    and watched.window() is self
                    and not isinstance(watched, (QLineEdit,
                                                 QAbstractSpinBox))):
                QApplication.focusWidget().clearFocus()
        elif (kind == QEvent.Type.KeyPress
              and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
              and isinstance(watched, (QLineEdit, QAbstractSpinBox))
              and isinstance(watched, QWidget) and watched.window() is self):
            QTimer.singleShot(0, self._leave_field)
        return False

    def _leave_field(self) -> None:
        if self._typing() and QApplication.focusWidget().window() is self:
            QApplication.focusWidget().clearFocus()

    def _focus_moved(self, _old, _new) -> None:
        self.pad.set_note("\n".join(TYPING_HELP) if self._typing() else "")

    # -- jogging -------------------------------------------------------------

    def _jog(self, axis: str, sign: int) -> None:
        # A key held down repeats: a step while one runs is dropped.
        if self.rig.lease.busy or not self.rig.ready:
            return
        jog = self.rig.jog

        def step():
            return self._stepped(jog.move(axis, sign), jog)

        self._run(step, "jogging")

    def _undo(self) -> None:
        if self.rig.lease.busy or not self.rig.ready:
            return
        jog = self.rig.jog

        def step():
            return self._stepped(jog.undo(), jog)

        self._run(step, "undoing a step")

    @staticmethod
    def _stepped(result, jog) -> Reached:
        if not result.ok:
            raise SliceRefused(result.reason)
        return Reached(result.position or jog.position, result.reason or None)

    def _step_changed(self, mm: float) -> None:
        if self.rig.jog is not None:
            self.rig.jog.step = min(self.rig.jog.steps,
                                    key=lambda s: abs(s - mm))
        self.view.set_step_line(self, step_chip_text(mm), step_ink(mm))

    # -- the grid ------------------------------------------------------------

    def _measured_corner(self) -> float | None:
        """The corner angle the cuts gave, when it is not the one set."""
        found = self._grid
        measured = getattr(found, "measured_deg", None)
        if measured is None:
            return None
        set_deg = (found.corner_deg if isinstance(found, Grid)
                   else self.state.grid_corner_deg)
        return measured if abs(measured - set_deg) >= OFFER_DEG else None

    def _grid_settings(self) -> tuple[float, float, float]:
        """The microscope's scale, the cuboids' size and the corner set."""
        self._keep_fields()
        pixel_map = self._microscope_map()
        mm_per_px = (pixel_map.mm_per_px if pixel_map is not None
                     else BENCH_MM_PER_PX)
        return mm_per_px, self.state.cuboid_mm, self.state.grid_corner_deg

    def _find_grid(self) -> None:
        """The grid on the frame shown, off the GUI thread: a second or two
        at 1600 x 1200."""
        if self._gridding is not None or self.camera is None:
            return
        if not self._microscope_shown():
            self.refuse("Show the microscope first.")
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self.refuse("No picture from the microscope.")
            return
        frame = frame.copy()
        self._grid_frame = frame
        self._keep_fields()
        pixel_map = self._microscope_map()
        mm_per_px = (pixel_map.mm_per_px if pixel_map is not None
                     else BENCH_MM_PER_PX)
        pitch, corner = self.state.cuboid_mm, self.state.grid_corner_deg

        def look():
            try:
                return find_grid(frame, pitch, corner, mm_per_px)
            except GridNotFound as refused:
                return refused

        worker = Worker(look, background=True, what="finding the grid")
        worker.finished.connect(self._grid_found)
        worker.failed.connect(self._grid_failed)
        self._gridding = worker
        self.grid_line.setText("Looking for the grid…")
        self._refresh()
        worker.start()

    def _grid_found(self, found) -> None:
        self._gridding = None
        self._grid = found
        words = grid_words(found)
        if isinstance(found, Grid) and found.cells:
            words += self._name_cells(found)
        else:
            self._names = {}
        if self._names and self._grid_frame is not None:
            self._known = (found, self._grid_frame)
        self.grid_line.setText(words)
        self._refresh()

    def _grid_failed(self, reason: str) -> None:
        self._gridding = None
        self._grid = None
        self.grid_line.setText("")
        self.refuse(reason)
        self._refresh()

    def _use_corner(self) -> None:
        measured = self._measured_corner()
        if measured is None:
            return
        self.corner_field.setValue(measured)
        self._keep_fields()
        self.rig._save()
        self._find_grid()

    def _clear_grid(self) -> None:
        self._grid = None
        self._names = {}
        self.grid_line.setText("")
        self._refresh()

    # -- the overview --------------------------------------------------------

    def _upper_mm_per_px(self, width: int) -> float:
        """The upper camera's scale at the slice: from the match when there
        is one, else the bench's for its mode."""
        match = self.state.overview_match
        if match is not None:
            pixel_map = self._microscope_map()
            micro = (pixel_map.mm_per_px if pixel_map is not None
                     else BENCH_MM_PER_PX)
            return micro / match.scale
        return self._upper_at_slice() * 2592 / width

    def _upper_at_slice(self) -> float:
        """The upper camera's scale at the slice, 2592 wide, before a match:
        the bench's over the microscope, the mock's on its deck."""
        return (MOCK_UPPER_MM_PER_PX if self.rig.mock
                else UPPER_AT_SLICE_MM_PER_PX)

    def _save_overview_pose(self) -> None:
        self._keep_fields()
        self._run(self.rig.save_overview_pose, "saving the overview position")

    def _at_overview_pose(self) -> bool:
        pose, here = self.state.overview_pose, self._pose
        return (pose is not None and here is not None and
                max(abs(a - b) for a, b in zip(pose, here)) <= OVERVIEW_AT_MM)

    def _reference_image(self) -> np.ndarray | None:
        """The slice's first overview, read from its file once."""
        held = self.state.slice_overview
        if held is None:
            return None
        if self._reference is None:
            image = cv2.imread(held.image)
            if image is None:
                return None
            self._reference = image
        return self._reference

    def _take_overview(self, retake: bool = False) -> None:
        """The first overview of the slice; with `retake`, taken again over
        the one there, the dish not moved since, its names kept. No rim is
        needed: without one the picture's middle stands for the dish's."""
        if self._overviewing is not None:
            return
        held = self.state.slice_overview
        if held is not None and not retake:
            self.refuse("This slice has its first overview.")
            return
        if held is None and retake:
            self.refuse("Take the first overview first.")
            return
        if self.role != "upper" or self.camera is None:
            self.refuse("Show the upper camera first.")
            return
        if not self._at_overview_pose():
            self.refuse("Go to the overview position first.")
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self.refuse("No picture from the upper camera.")
            return
        frame = frame.copy()
        width = frame.shape[1]
        radius = (self.state.dish_diameter_mm / 2
                  / self._upper_mm_per_px(width))
        folder = self._frames_folder()
        path = folder / f"overview_{datetime.now():%Y%m%d_%H%M%S}.png"

        def look():
            try:
                dish, seen = find_dish(frame, radius), True
            except NotFound:
                h, w = frame.shape[:2]
                dish, seen = Dish(center=(w / 2.0, h / 2.0),
                                  radius=radius), False
            folder.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".png", frame)
            if not ok:
                raise OSError("the overview could not be encoded")
            path.write_bytes(data.tobytes())
            return dish, seen, frame, str(path), retake

        worker = Worker(look, background=True, what="taking the overview")
        worker.finished.connect(self._overview_taken)
        worker.failed.connect(self._overview_failed)
        self._overviewing = worker
        self._refresh()
        worker.start()

    def _overview_taken(self, result) -> None:
        self._overviewing = None
        if isinstance(result, NotFound):
            self.refuse(str(result))
            self._refresh()
            return
        dish, seen, frame, path, retake = result
        held = self.state.slice_overview
        if retake and held is not None:
            # The dish not moved: the names and the match go on as they were.
            held.image = path
            held.taken_at = datetime.now().astimezone()
            self._reference = frame
            self.rig._save()
            self.tell("Overview taken again.")
            if self.overview_switch.isChecked():
                self._overview_toggled(True)
            self._refresh()
            return
        self._keep_slice_names()
        self.state.slice_overview = SliceOverview(
            image=path, taken_at=datetime.now().astimezone(),
            name=self.state.slice_name, before=self.state.slice_before,
            after=self.state.slice_after,
            dish_center=dish.center, dish_radius=dish.radius,
            rim_seen=seen)
        self._reference = frame
        self._names = {}
        self.rig._save()
        self.tell("First overview of this slice taken.")
        if self.overview_switch.isChecked():
            self._overview_toggled(True)
        self._refresh()

    def _overview_failed(self, reason: str) -> None:
        self._overviewing = None
        self.refuse(reason)
        self._refresh()

    def _dish_before(self) -> Dish | None:
        held = self.state.slice_overview
        return None if held is None else Dish(center=tuple(held.dish_center),
                                              radius=held.dish_radius)

    def _move(self) -> Moved | None:
        """The slice's shift since its first overview, as the moves of the
        dish measured it."""
        held = self.state.slice_overview
        return None if held is None else Moved(tuple(held.shift))

    def _shift_mm(self) -> tuple[float, float]:
        held = self.state.slice_overview
        if held is None:
            return (0.0, 0.0)
        width = (self.state.overview_match.upper_size[0]
                 if self.state.overview_match is not None else 2592)
        scale = self._upper_mm_per_px(width)
        return tuple(float(v) * scale for v in held.shift)

    def _match_microscope(self) -> None:
        if self._matching is not None:
            return
        if self._match_dialog is not None:
            self._match_dialog.raise_()
            return
        if not self._microscope_shown() or self.camera is None:
            self.refuse("Show the microscope first.")
            return
        upper = self._reference_image()
        if upper is None:
            self.refuse("Take the first overview first.")
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self.refuse("No picture from the microscope.")
            return
        frame = frame.copy()
        pixel_map = self._microscope_map()
        micro = (pixel_map.mm_per_px if pixel_map is not None
                 else BENCH_MM_PER_PX)
        guess = micro / (self._upper_at_slice() * 2592 / upper.shape[1])
        # The mock's two pictures are mirrors: said there, never stored.
        mirrored = self.state.overview_mirrored or (self.rig.mock
                                                    and MOCK_MIRRORED)

        earlier = self.state.overview_match
        if self._match_dialog is not None:
            self._match_dialog.close()
        dialog = MatchDialog(
            frame, upper, mirrored=mirrored, parent=self,
            earlier=registration_of(earlier) if earlier is not None
            and tuple(earlier.upper_size) == (upper.shape[1], upper.shape[0])
            and tuple(earlier.micro_size) == (frame.shape[1], frame.shape[0])
            else None)
        dialog.search_requested.connect(
            lambda box: self._run_match(frame, upper, box, guess, mirrored))
        dialog.accepted_match.connect(self._matched)
        dialog.finished.connect(self._match_dialog_closed)
        self._match_dialog = dialog
        dialog.open()

    def _match_dialog_closed(self, _result=None) -> None:
        self._match_dialog = None
        self._refresh()

    def _run_match(self, frame, upper, box, guess, mirrored) -> None:
        """The search the Match dialog asks for, off the GUI thread: in and
        round the box drawn, or the whole overview without one."""
        if self._matching is not None:
            return

        def match():
            try:
                if box is None:
                    return register(frame, upper, guess, mirrored=mirrored)
                return register_in(frame, upper, box, mirrored=mirrored)
            except NotFound as refused:
                return refused

        worker = Worker(match, background=True,
                        what="matching the microscope")
        worker.finished.connect(self._match_found)
        worker.failed.connect(self._match_failed)
        self._matching = worker
        self.match_line.setText("Matching the microscope…")
        self._refresh()
        worker.start()

    def _match_found(self, found) -> None:
        self._matching = None
        if self._match_dialog is not None:
            self._match_dialog.show_found(found)
        elif isinstance(found, NotFound):
            self.refuse(str(found))
        self._refresh()

    def _matched(self, found) -> None:
        """A match accepted in the Match dialog, kept."""
        self._matching = None
        if isinstance(found, NotFound):
            self.refuse(str(found))
            self._refresh()
            return
        upper = self._reference_image()
        self.state.overview_match = OverviewMatch(
            matrix=[list(row) for row in found.matrix], scale=found.scale,
            turn_deg=found.turn_deg, mirrored=found.mirrored,
            score=found.score, micro_size=found.micro_size,
            upper_size=(upper.shape[1], upper.shape[0]),
            micro_device=cameras.device_of(self.state, "microscope"),
            upper_device=cameras.device_of(self.state, "upper"),
            measured_at=datetime.now().astimezone())
        self.rig._save()
        self.tell("Microscope matched in the overview.")
        if not self.overview_switch.isChecked():
            self.overview_switch.setChecked(True)
        self._refresh()

    def _match_failed(self, reason: str) -> None:
        self._matching = None
        if self._match_dialog is not None:
            self._match_dialog.show_found(reason)
        else:
            self.refuse(reason)
        self._refresh()

    def _new_slice(self) -> None:
        answer = QMessageBox.question(
            self, "New slice",
            "Start a new slice? This slice's overview and numbering are "
            "forgotten.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.state.slice_overview = None
        self._reference = None
        self._names = {}
        self._chosen_cell = None
        # The next in the stack, by default: this one before it.
        state = self.state
        state.slice_before, state.slice_after = state.slice_name, ""
        state.slice_name = next_name(state.slice_name)
        for key, field in self.slice_fields.items():
            field.setText(getattr(state, key))
        self.rig._save()
        self.overview_switch.setChecked(False)
        self._refresh()

    def _keep_slice_names(self) -> None:
        """The slice's name and neighbors as typed; into its overview too
        once it has one."""
        state = self.state
        for key, field in self.slice_fields.items():
            setattr(state, key, field.text().strip())
        held = state.slice_overview
        if held is not None:
            held.name, held.before, held.after = (
                state.slice_name, state.slice_before, state.slice_after)
        self.rig._save()

    def _overview_toggled(self, on: bool) -> None:
        """The first overview: over the live upper picture at the opacity
        chosen (`Blended`), else held alone."""
        if on:
            image = self._overview_frame()
            if image is None:
                self.refuse("Take the first overview first.")
                self.overview_switch.setChecked(False)
                return
            live = (self.role == "upper" and self.camera is not None
                    and tuple(self.camera.resolution)
                    == (image.shape[1], image.shape[0]))
            if live:
                self.view.set_camera(Blended(
                    self.camera, image, self.overview_opacity.value() / 100))
                self.view.resume()
            else:
                self._unblend()
                self.view.hold(image)
        else:
            self._unblend()
            self.view.resume()
        self._refresh()

    def _unblend(self) -> None:
        if isinstance(self.view._camera, Blended):
            self.view.set_camera(self.camera)

    def _opacity_changed(self, value: int) -> None:
        for slider, label in self._opacity_sliders:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            label.setText(f"{value}%")
        if isinstance(self.view._camera, Blended):
            self.view._camera.opacity = value / 100

    def _dish_overview_toggled(self, on: bool) -> None:
        """While the dish is moved: the upper camera to the overview
        position and the first overview over its live picture, for the dish
        to be put back by hand; off, the microscope again."""
        if on:
            if self._moving != "move" or self._overview_frame() is None:
                self._dish_overview_off()
                return
            self._blend_wanted = True
            if self._at_overview_pose():
                self._show_upper_blended()
            elif not self._run(self.rig.to_overview_pose,
                               "going to the overview position",
                               then=lambda _r: self._show_upper_blended()):
                self._dish_overview_off()
                return
        else:
            self._blend_wanted = False
            self._unblend()
            if self._moving == "move" and self.shown != "microscope":
                self._show_role("microscope")
        self._refresh()

    def _dish_overview_off(self) -> None:
        """The Dish page's Show overview off, no camera switched."""
        self._blend_wanted = False
        self.dish_overview_switch.blockSignals(True)
        self.dish_overview_switch.setChecked(False)
        self.dish_overview_switch.blockSignals(False)
        self._unblend()

    def _show_upper_blended(self) -> None:
        if not self._blend_wanted:
            return
        if self.shown == "upper" and self.role == "upper" \
                and self.camera is not None:
            self._apply_blend()
        else:
            self._show_role("upper")        # blended once it opens
        self._refresh()

    def _apply_blend(self) -> None:
        image = self._overview_frame()
        if (image is None or self.role != "upper" or self.camera is None
                or tuple(self.camera.resolution)
                != (image.shape[1], image.shape[0])):
            return
        self.view.set_camera(Blended(self.camera, image,
                                     self.dish_opacity.value() / 100))
        self.view.resume()

    def _overview_frame(self) -> np.ndarray | None:
        """The first overview: what the slice's names are measured on."""
        image = self._reference_image()
        return None if image is None else image.copy()

    def _overview_marks(self) -> list:
        """On the first overview: the dish's rim, where the microscope looks
        now, and its grid's cells by the slice's names."""
        before = self._dish_before()
        if before is None:
            return []
        # No rim drawn: the bench's upper camera does not see all of it.
        marks = []
        match = self.state.overview_match
        if match is None:
            return marks
        registration = registration_of(match)
        move = self._move()
        field = registration.field()
        if move is not None:
            field = move.back(field)
        marks.append(overlays.Polyline(points=np.rint(field).astype(np.int32),
                                       closed=True, color=FIELD_COLOR,
                                       thickness=2))
        if isinstance(self._grid, Grid) and self._names:
            for cell in self._grid.cells:
                corners = registration.to_upper(cell.corners)
                if move is not None:
                    corners = move.back(corners)
                marks.append(overlays.Polyline(
                    points=np.rint(corners).astype(np.int32), closed=True,
                    color=GRID_COLOR, thickness=1))
        return marks

    def _name_cells(self, found: Grid) -> str:
        """The cells of a grid named on the slice's lattice, the lattice
        set by the first grid after the match. Returns words to add."""
        held, match = self.state.slice_overview, self.state.overview_match
        self._names = {}
        if held is None or match is None:
            return ""
        if tuple(match.micro_size) != (self._size()):
            return ""
        if self._must_calibrate:
            return " · the dish may have moved: Dish calibration first"
        registration = registration_of(match)
        lattice = lattice_of(held)
        try:
            if lattice is None:
                lattice = Lattice.from_grid(found, registration, self._move(),
                                            middle=held.dish_center)
                held.lattice = (lattice.origin, lattice.col_step,
                                lattice.row_step)
                self.rig._save()
                self._turn = 0.0
            else:
                self._turn = lattice.turn_of(found, registration)
        except NotFound:
            return ""
        named = lattice.name(found, registration, self._move())
        self._names = {cell.name: name for cell, name, _ in named}
        unsure = max(off for _, _, off in named) > UNSURE_CELLS
        first = self._names.get("R1C1", "")
        words = f" · top left {first} of the slice"
        if abs(self._turn) >= TURNED_DEG:
            words += f" · dish turned {self._turn:+.1f}°: turn it back"
        if unsure:
            words += " · numbering unsure: move the dish again"
        return words

    # -- moving the dish -----------------------------------------------------

    def _start_move(self) -> None:
        """Move dish: the grid found here drawn where it is, the dish moved
        by hand along it."""
        held, match = self.state.slice_overview, self.state.overview_match
        if self._moving is not None:
            return
        if not self._microscope_shown() or self.camera is None:
            self.refuse("Show the microscope first.")
            return
        if held is None or match is None or held.lattice is None:
            self.refuse("Match the microscope and find the first grid first.")
            return
        if self._must_calibrate:
            if self._manual_from is None:
                self.refuse("Find the grid here first.")
                return
        elif not isinstance(self._grid, Grid) or not self._names:
            self.refuse("Find the grid here first.")
            return
        if self.state.overview_pose is None:
            self.refuse("Save the overview position first.")
            return
        pose = self.state.overview_pose
        problem = self.rig.overview_refusal(pose[2], pose[:2])
        if problem:
            self.refuse(problem)
            return
        # The tool out of the dish before a hand moves it; the picture
        # before taken once it is up, the tool out of focus in both.
        self._moving = "rise"
        self._move_turn = None
        self._move_seen = False
        self.move_line.setText("Raising the tool…")
        self.overview_switch.setChecked(False)
        self.step = "dish"
        self.side.setCurrentWidget(self.move_page)
        if not self._run(self.rig.clear_of_dish, "raising the tool",
                         then=lambda _r: QTimer.singleShot(
                             SETTLE_MS, self._raised_for_move)):
            self._end_move()
            return
        self._refresh()

    def _raised_for_move(self) -> None:
        if self._moving != "rise":
            return
        if not self._microscope_shown() or self.camera is None:
            self._end_move()
            self.refuse("Show the microscope first.")
            return
        if self._must_calibrate:
            # The picture changed in Manual: the one it was entered with.
            self._before = self._manual_from
        else:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                self._end_move()
                self.refuse("No picture from the microscope.")
                return
            self._before = (self._grid, frame.copy())
        self._moving = "move"
        self.move_line.setText("")
        self._move_timer.start()
        self._refresh()

    def _cancel_move(self) -> None:
        if self._moving != "move":
            return
        self._end_move()
        self.tell("Moving canceled. Nothing measured.")

    def _end_move(self) -> None:
        self._move_timer.stop()
        self._dish_overview_off()
        self._moving = None
        self._before = None
        self._move_rim = None
        self._move_due = False
        self.step = "picking"
        self.side.setCurrentWidget(self.pages["picking"])
        self._refresh()

    def _look_while_moving(self) -> None:
        """The cuts' angle against the grid before, off the GUI thread."""
        if (self._moving != "move" or self._move_look is not None
                or self.camera is None or not self._microscope_shown()):
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return
        mm_per_px, pitch, corner = self._grid_settings()

        def look():
            try:
                return find_grid(frame, pitch, corner, mm_per_px)
            except GridNotFound:
                return None

        worker = Worker(look, background=True, what="looking at the cuts")
        worker.finished.connect(self._looked_while_moving)
        worker.failed.connect(self._looked_while_moving)
        self._move_look = worker
        worker.start()

    def _looked_while_moving(self, found) -> None:
        self._move_look = None
        if self._moving != "move" or self._before is None:
            return
        self._move_seen = True
        self._move_turn = (grid_turn(self._before[0], found)
                           if isinstance(found, Grid) else None)
        self._refresh()

    def _turned_too_far(self) -> bool:
        return (self._move_turn is not None
                and abs(self._move_turn) >= TURNED_DEG)

    def _finish_move(self) -> None:
        """Finish moving: the upper camera over the dish, its rim, then the
        microscope's grid, each by itself."""
        if self._moving != "move" or self._turned_too_far():
            return
        self._move_timer.stop()
        self._dish_overview_off()
        self._moving = "upper"
        self.move_line.setText("Going to the overview position…")
        if not self._run(self.rig.to_overview_pose,
                         "going to the overview position",
                         then=lambda _result: self._at_overview()):
            self._moving = "move"
            self._move_timer.start()
        self._refresh()

    def _at_overview(self) -> None:
        if self._moving != "upper":
            return
        self.move_line.setText("Measuring the shift…")
        if self.shown != "upper":
            self._show_role("upper")
        self._move_on()

    def _move_on(self) -> None:
        """The next automatic step of a move, once its camera is open and
        has settled."""
        if self._move_due or self._opening is not None or self.camera is None:
            return
        if self._moving == "upper" and self.role == "upper" \
                and self._worker is None:
            self._move_due = True
            QTimer.singleShot(SETTLE_MS, self._rim_after_move)
        elif self._moving == "micro" and self._microscope_shown():
            self._move_due = True
            QTimer.singleShot(SETTLE_MS, self._grid_after_move)

    def _move_failed(self, reason: str) -> None:
        """A step of the move failed: back to moving, the reason said."""
        self._move_work = None
        self._move_due = False
        self._moving = "move"
        self._move_rim = None
        self.move_line.setText(reason)
        self.refuse(reason)
        if self.shown != "microscope":
            self._show_role("microscope")
        self._move_timer.start()
        self._refresh()

    def _rim_after_move(self) -> None:
        self._move_due = False
        if self._moving != "upper" or self.role != "upper" \
                or self.camera is None:
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self._move_failed("No picture from the upper camera.")
            return
        frame = frame.copy()
        radius = (self.state.dish_diameter_mm / 2
                  / self._upper_mm_per_px(frame.shape[1]))
        folder = self._frames_folder()
        path = folder / f"overview_{datetime.now():%Y%m%d_%H%M%S}.png"

        def look():
            try:
                dish = find_dish(frame, radius)
            except NotFound as refused:
                return refused
            folder.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".png", frame)
            if ok:
                path.write_bytes(data.tobytes())
            return dish

        worker = Worker(look, background=True, what="finding the dish")
        worker.finished.connect(self._rim_found)
        worker.failed.connect(self._move_failed)
        self._move_work = worker
        worker.start()

    def _rim_found(self, found) -> None:
        self._move_work = None
        if self._moving != "upper":
            return
        # No rim found: the microscope looks wider for the picture before.
        self._move_rim = None if isinstance(found, NotFound) else found
        self._moving = "micro"
        self.move_line.setText("Finding the grid…")
        self._show_role("microscope")
        self._move_on()
        self._refresh()

    def _grid_after_move(self) -> None:
        """The shift: the rim's, then the picture before found near it in
        the one now; the grid now named by it."""
        self._move_due = False
        held, match = self.state.slice_overview, self.state.overview_match
        if (self._moving != "micro" or self.camera is None
                or held is None or match is None or self._before is None):
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self._move_failed("No picture from the microscope.")
            return
        after = frame.copy()
        before = self._before[1]
        registration = registration_of(match)
        last_rim = held.rim_center or (held.dish_center if held.rim_seen
                                       else None)
        mm_per_px, pitch, corner = self._grid_settings()
        if self._move_rim is not None and last_rim is not None:
            rim_shift = (np.subtract(self._move_rim.center, last_rim)
                         / self.state.rim_to_slice)
            guess = micro_shift(registration, rim_shift)
            search, rough = OVERLAP_SEARCH_MM / mm_per_px, True
        else:
            guess = np.zeros(2)
            search, rough = OVERLAP_WIDE_MM / mm_per_px, False

        def look():
            try:
                overlap = match_overlap(before, after, guess, search)
                shift, why = np.asarray(overlap.shift), ""
            except NotFound as refused:
                if not rough:
                    raise
                shift, why = guess, str(refused)
            try:
                found = find_grid(after, pitch, corner, mm_per_px)
            except GridNotFound as refused:
                found = refused
            return shift, why, found, after

        worker = Worker(look, background=True, what="finding the grid")
        worker.finished.connect(self._moved)
        worker.failed.connect(self._move_failed)
        self._move_work = worker
        worker.start()

    def _moved(self, result) -> None:
        self._move_work = None
        held, match = self.state.slice_overview, self.state.overview_match
        if self._moving != "micro" or held is None or match is None:
            return
        shift, why, found, after = result
        moved = upper_shift(registration_of(match), shift)
        held.shift = tuple(float(v) for v in np.add(held.shift, moved))
        if self._move_rim is not None:
            held.rim_center = tuple(float(v) for v in self._move_rim.center)
        held.moves += 1
        self.rig._save()
        mm = np.asarray(shift) * self._grid_settings()[0]
        words = moved_words(mm)
        words = (f"{words[:-1]}, from the rim only: {why[0].lower()}{why[1:]}"
                 if why else words)
        self._end_move()
        self._must_calibrate = False
        self._manual_from = None
        self._grid = found
        self._grid_frame = after
        line = grid_words(found)
        if isinstance(found, Grid) and found.cells:
            line += self._name_cells(found)
        else:
            self._names = {}
        if self._names:
            self._known = (found, after)
        self.grid_line.setText(line)
        self.tell(words)
        self._refresh()

    # -- picking ---------------------------------------------------------------

    def _blades_mounted_otherwise(self) -> bool:
        """The blades the last Calibrate measured, on the grid shown, not
        pointing left and up as the tool is always mounted."""
        state = self.state
        if (not isinstance(self._grid, Grid) or not self._grid.cells
                or state.blade_across_px is None or state.blade_up_px is None):
            return False
        return picking.Blades.on(self._grid, state.blade_across_px,
                                 state.blade_up_px) != picking.LEFT_UP

    def _choice(self) -> picking.Choice | None:
        """The cuboid next by the rules, or why none; None while there is
        nothing to choose from (no names here)."""
        held = self.state.slice_overview
        if (held is None or not isinstance(self._grid, Grid)
                or not self._names or self._must_calibrate):
            return None
        return picking.choose(self._grid, self._names, self._size(),
                              picked=held.picked, skipped=held.skipped,
                              last=held.picked[-1] if held.picked else None)

    def _next_target(self) -> picking.Ranked | None:
        """The cuboid chosen in Continue while it is still there, else the
        rules' choice."""
        held = self.state.slice_overview
        chosen = self._chosen_cell
        if chosen is not None and held is not None \
                and chosen not in held.picked and chosen not in held.skipped:
            for cell in self._grid.cells if isinstance(self._grid, Grid) \
                    else ():
                if self._names.get(cell.name) == chosen:
                    there = {picking.row_col(n) for n in self._names.values()
                             if n not in held.picked and n not in held.skipped}
                    sides = picking.touching(picking.row_col(chosen), there)
                    return picking.Ranked(cell, chosen,
                                          -1 if sides is None else sides)
        choice = self._choice()
        return None if choice is None else choice.target

    def _cut_refusal(self, target) -> str:
        """Why the next cuboid is not to be cut now, or ""."""
        if target is None:
            return "No cuboid to cut."
        if not self._microscope_shown():
            return "Show the microscope first."
        if self.rig.tip.attached is not True:
            return "Put the tool on first."
        if self._microscope_map() is None:
            return "Calibrate first."
        if self.state.map_z_mm is None:
            return "Calibrate again: the membrane's height is not known."
        if self._blades_mounted_otherwise():
            return "The blades do not point left and up. Check the tool."
        return ""

    def _cut_target(self) -> None:
        """Cut: the L's corner on the next cuboid's bottom right, through
        the map, then the layers down (`Rig.cut_free`)."""
        target = self._next_target()
        problem = self._cut_refusal(target)
        if problem:
            self.refuse(problem)
            return
        if not self._heights_checked():
            return
        pixel_map = self._microscope_map()
        u, v = target.cell.corners[2]
        xy = tuple(float(c) for c in pixel_map.robot(u, v))
        self._cut_cell = target.name
        self._drag_shift_px = None
        frame = self._frame_of_grid()
        looked = (None if frame is None else recheck.Target(
            frame, tuple(target.cell.corners), pixel_map))
        self._run(self.rig.cut_free, f"cutting {target.name}", run=True,
                  then=lambda _result: self._advance("cut"),
                  xy=xy, camera=self.camera, target=looked)

    def _heights_checked(self) -> bool:
        """Before a cut with the surfaces not all measured, asked once
        while the program runs: cut anyway, or to Heights."""
        if self._heights_agreed or surface.all_measured(self.state):
            return True
        answer = self._ask_heights()
        if answer == "cut":
            self._heights_agreed = True
            return True
        if answer == "measure":
            self._show_step("heights")
        return False

    def _ask_heights(self) -> str:
        """"cut", "measure" or "" (canceled)."""
        box = QMessageBox(QMessageBox.Icon.Warning, "Heights not measured",
                          HEIGHTS_ASK, parent=self)
        cut = box.addButton("Cut anyway", QMessageBox.ButtonRole.AcceptRole)
        measure = box.addButton("Measure heights",
                                QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(measure)
        box.exec()
        return {cut: "cut", measure: "measure"}.get(box.clickedButton(), "")

    def _frame_of_grid(self):
        """The picture the grid shown was found on, or None."""
        if self._known is not None and self._known[0] is self._grid:
            return self._known[1]
        return self._grid_frame if self._grid is not None else None

    def _drag_refusal(self) -> str:
        if self.rig.cut_at is None:
            return "Cut first."
        if self._cut_cell is None or not isinstance(self._grid, Grid):
            return "Find the grid again."
        if self._microscope_map() is None:
            return "Calibrate first."
        return ""

    def _drag_target(self) -> None:
        """Drag out: the cuboid cut last to the nearest clear spot
        (`drag.choose`), the tool moved by the same on the picture through
        the map."""
        problem = self._drag_refusal()
        if problem:
            self.refuse(problem)
            return
        held = self.state.slice_overview
        gone = set(held.picked) | set(held.skipped) if held else set()
        cell = next((c for c in self._grid.cells
                     if self._names.get(c.name) == self._cut_cell), None)
        if cell is None:
            self.refuse(f"{self._cut_cell} is not in the grid shown.")
            return
        left = [c for c in self._grid.cells if c is not cell
                and self._names.get(c.name) not in (None, *gone)]
        pixel_map = self._microscope_map()
        found = drag.choose(cell, left, self._size(), pixel_map.mm_per_px,
                            self.state.cuboid_mm, self.rig.drag_settings())
        if isinstance(found, str):
            self.refuse(found)
            return
        start = np.array(found.start)
        x, y, _z = self.rig.cut_at

        def robot(step):
            moved = (pixel_map.robot(*(start + np.asarray(step)))
                     - pixel_map.robot(*start))
            return (x + float(moved[0]), y + float(moved[1]))

        self._drag_shift_px = tuple(float(v) for v in found.shift)
        self._run(self.rig.drag_out, f"dragging {self._cut_cell}", run=True,
                  then=lambda _result: self._advance("drag"),
                  xy=robot(found.shift),
                  via=tuple(robot(step) for step in found.path[:-1]))

    def _pick_refusal(self) -> str:
        if self.rig.dragged_to is None:
            return "Drag out first."
        if self._cut_cell is None:
            return "Cut first."
        return ""

    def _pick_regions(self) -> check.Regions | None:
        """The cuboid's cell, the spot it was dragged to and its neighbors
        left, on the grid shown; None without them."""
        if not isinstance(self._grid, Grid) or self._drag_shift_px is None:
            return None
        cell = next((c for c in self._grid.cells
                     if self._names.get(c.name) == self._cut_cell), None)
        if cell is None:
            return None
        held = self.state.slice_overview
        gone = set(held.picked) | set(held.skipped) if held else set()
        row, col = picking.row_col(self._cut_cell)
        neighbors = {}
        for other in self._grid.cells:
            name = self._names.get(other.name)
            if name in (None, self._cut_cell, *gone):
                continue
            r, c = picking.row_col(name)
            if max(abs(r - row), abs(c - col)) == 1:
                neighbors[name] = tuple(other.corners)
        # As the slice lies now: drifted since the grid (`recheck`).
        sx, sy = self.rig.cut_shift_px

        def now(corners):
            return tuple((u + sx, v + sy) for u, v in corners)

        dx, dy = self._drag_shift_px
        spot = tuple((u + dx, v + dy) for u, v in now(cell.corners))
        return check.Regions(now(cell.corners), spot,
                             {name: now(c) for name, c in neighbors.items()})

    def _pick_target(self) -> None:
        """Pick up: aspirate the cuboid dragged out, rise, and the
        microscope's picture before the cut against the one now
        (`Rig.pick_up`)."""
        problem = self._pick_refusal()
        if problem:
            self.refuse(problem)
            return
        name = self._cut_cell
        camera = self.camera if self._microscope_shown() else None
        self._run(self.rig.pick_up, f"picking up {name}", run=True,
                  then=lambda _result: self._picked_up(name), camera=camera,
                  regions=self._pick_regions(), name=name)

    def _wash_refusal(self) -> str:
        if self.rig.tip.attached is not True:
            return "Put the tool on first."
        if self.state.in_tip_ul <= 0:
            return "Pick a cuboid up first."
        if self.rig.lower_map() is None:
            return "Calibrate the lower camera first."
        return ""

    def _wash(self) -> None:
        """Wash: the cuboid let out over the lower camera, in and out again
        (`Rig.wash`), then the lower camera shown and its cuboids counted."""
        problem = self._wash_refusal()
        if problem:
            self.refuse(problem)
            return
        self._wash_count = None
        self._run(self.rig.wash, "washing", run=True,
                  then=lambda _result: self._washed())

    def _washed(self) -> None:
        self._count_due = True
        if self.shown != "lower":
            self._show_role("lower")
        self._count_washed()

    def _count_washed(self) -> None:
        """The cuboids in the washing plate counted off the GUI thread, once
        the lower camera is open after a wash."""
        if (not self._count_due or self._counting is not None
                or self._opening is not None or self.camera is None
                or self.role != "lower"):
            return
        self._count_due = False
        camera, counter = self.camera, self._counter
        pixel_map = self.rig.lower_map()
        mm_per_px = None if pixel_map is None else pixel_map.mm_per_px
        name, cuboid_mm = self.state.cuboid_model, self.state.cuboid_mm

        def count():
            frame = camera.read_after(time.monotonic(), skip=2, timeout=10.0)
            return counter.count(frame, name=name, mm_per_px=mm_per_px,
                                 cuboid_mm=cuboid_mm)

        worker = Worker(count, background=True, what="counting the cuboids")
        worker.finished.connect(self._counted)
        worker.failed.connect(self._count_failed)
        self._counting = worker
        self._refresh()
        worker.start()

    def _counted(self, found: wash.Count) -> None:
        """One: on to picking it up again. None or more: for the operator,
        the tool over the middle, said in a box."""
        self._counting = None
        self._wash_count = found
        if found.n == 1:
            self.tell(found.said())
            self._advance("wash")
        else:
            self._halt()
            words = (f"{found.said()} The tool is over the middle. "
                     + ("Look at the blade." if found.n == 0 else
                        "Choose the cuboid by hand."))
            box = QMessageBox(QMessageBox.Icon.Information, "Washing plate",
                              words, QMessageBox.StandardButton.Ok, self)
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()
            self._wash_notice = box
        self._refresh()

    def _count_failed(self, reason: str) -> None:
        self._counting = None
        self.refuse(f"The cuboids were not counted: {reason}")
        self._halt()
        self._refresh()

    def _wash_marks(self) -> list:
        """The count's boxes on the lower camera: a cuboid's size orange,
        the others gray."""
        found = self._wash_count
        if found is None:
            return []
        sized = set(found.cuboids)
        return [overlays.Polyline(
            points=np.rint([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                           ).astype(np.int32),
            closed=True, color=TARGET_COLOR if box in sized else PICK_COLOR,
            thickness=4 if box in sized else 2)
            for box in found.boxes for x0, y0, x1, y1 in (box,)]

    # -- Confirm and Auto: the steps in order -------------------------------

    def _mode(self) -> str:
        return self.mode_choice.currentText()

    def _advance(self, done: str) -> None:
        """`done` made, by its button or by the mode: the next step is the
        one after it; Auto goes on to it unless a pause was asked for."""
        self._phase = STEP_AFTER[done]
        if not self._auto:
            return
        if self._pause_asked or self._mode() != "Auto":
            self._halt("Paused.")
            return
        QTimer.singleShot(0, self._do_phase)

    def _halt(self, words: str = "") -> None:
        """Auto stops where it is; the step next stays."""
        if self._auto and words:
            self.tell(words)
        self._auto = False
        self._pause_asked = False
        self._phase_due = False

    def _step_pressed(self) -> None:
        """Confirm: the step next, once. Auto: on, or a pause asked for (the
        step in hand ends first)."""
        if self._mode() == "Auto":
            if self._auto:
                self._pause_asked = True
                self.tell("Pausing after this step.")
                self._refresh()
                return
            self._auto = True
            self._pause_asked = False
        self._do_phase()

    def _do_phase(self) -> None:
        """The step next, as its button does it. One that needs the
        microscope's picture waits for it to open; one refused stops Auto."""
        phase = self._phase
        if self._worker is not None or self._counting is not None \
                or self._photographing is not None:
            return
        if phase in ("cut", "pick") and not self._microscope_shown():
            self._phase_due = True
            if self.shown != "microscope":
                self._show_role("microscope")
            return
        if phase == "cut":
            words = ("" if self._next_target() is not None
                     else self.target_line.text() or "No cuboid to cut.")
            words = words or self._plate_refusal()
            if words:
                self._halt()
                self.refuse(words)
                self._refresh()
                return
        handler = {"cut": self._cut_target, "drag": self._drag_target,
                   "pick": self._pick_target, "wash": self._wash,
                   "repick": self._repick_counted,
                   "deposit": self._deposit}[phase]
        handler()
        if self._worker is None:                  # refused: said already
            self._halt()
        self._refresh()

    def _repick_counted(self) -> None:
        """Pick up again: the one cuboid the washing plate's count found,
        from the middle of its box."""
        found = self._wash_count
        if found is None or found.n != 1:
            self.refuse("Double-click the cuboid to pick it up again.")
            return
        x0, y0, x1, y1 = found.cuboids[0]
        problem = self._repick_refusal()
        if problem:
            self.refuse(problem)
            return
        self._run(self.rig.repick, "picking up again", run=True,
                  then=lambda _result: self._advance("repick"),
                  u=(x0 + x1) / 2.0, v=(y0 + y1) / 2.0)

    def _show_mode(self, free: bool) -> None:
        mode = self._mode()
        next_words = STEP_WORDS[self._phase]
        self.step_button.setVisible(mode != "Manual")
        if mode == "Auto":
            self.step_button.setText("Pause" if self._auto else "Run")
            self.step_button.setEnabled(not self._pause_asked and (
                self._auto or free))
            self.mode_line.setText(
                (f"Running · {next_words}" if not self._pause_asked
                 else "Pausing after this step.") if self._auto
                else f"Next: {next_words}")
        elif mode == "Confirm":
            self.step_button.setText(next_words)
            self.step_button.setEnabled(free)
            self.mode_line.setText("One step a press.")
        else:
            self.mode_line.setText(f"Next: {next_words}")
        self.mode_choice.setEnabled(not self._auto)

    def _double_clicked(self, u: float, v: float) -> None:
        """On the lower camera, while picking: the cuboid double-clicked
        (the middle of its box, else the spot itself) picked up again."""
        if self.role != "lower" or self.step != "picking":
            return
        found = self._wash_count
        if found is not None:
            for x0, y0, x1, y1 in found.boxes:
                if x0 <= u <= x1 and y0 <= v <= y1:
                    u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                    break
        problem = self._repick_refusal()
        if problem:
            self.refuse(problem)
            return
        self._run(self.rig.repick, "picking up again", run=True,
                  then=lambda _result: self._advance("repick"), u=u, v=v)

    def _repick_refusal(self) -> str:
        if self.rig.tip.attached is not True:
            return "Put the tool on first."
        if self.rig.lower_map() is None:
            return "Calibrate the lower camera first."
        if self.state.in_tip_ul > 0:
            return "The tip is not empty."
        return ""

    def _deposit_refusal(self) -> str:
        if self.rig.tip.attached is not True:
            return "Put the tool on first."
        if self.state.in_tip_ul <= 0:
            return "Pick a cuboid up first."
        return self._plate_refusal()

    def _plate_refusal(self) -> str:
        """Why the plate cannot take a cuboid now, or ""."""
        if self.wells.chosen() is None:
            return "Put a plate on the deck first."
        slot, _labware_id, definition = self.wells.chosen()[:3]
        if self.rig.plate_fit(int(slot), definition) is None:
            return "Align the plate first."
        if self.rig.placement(int(slot), definition).full:
            return "The plate is full. Replace it."
        return ""

    def _deposit(self) -> None:
        """Into the well: the cuboid in the tip into the plate's next well
        (`Rig.deposit`), then the well's photo with the upper camera."""
        problem = self._deposit_refusal()
        if problem:
            self.refuse(problem)
            return
        slot, _labware_id, definition = self.wells.chosen()[:3]
        cell = self._carrying or "?"
        self._run(self.rig.deposit, f"putting {cell} into the well",
                  run=True, then=lambda _result: self._deposited(slot),
                  slot=int(slot), definition=definition,
                  plate_name=definition.display_name, cell=cell)

    def _deposited(self, slot) -> None:
        self._phase = STEP_AFTER["deposit"]
        self._carrying = None
        self._wash_count = None
        held = next((definition for at_slot, _entry, definition
                     in self.rig.plates() if str(at_slot) == str(slot)), None)
        if held is not None:
            following = self.rig.placement(int(slot), held).next_well
            if following is not None:
                self.wells.choose(slot, following)
        deposit = self.rig.last_deposit
        if deposit is None or not deposit.photo:
            self._advance("deposit")
            return
        if self.state.upper_offset_mm is None or held is None:
            log.warning("the upper camera's offset is not saved: the well's "
                        "photo is taken where the camera is")
            self._photo_ready(deposit.photo)
            return
        self._run(self.rig.to_photo, "moving the upper camera to the well",
                  then=lambda _result: self._photo_ready(deposit.photo),
                  slot=int(slot), definition=held, well=deposit.well)

    def _photo_ready(self, name: str) -> None:
        self._photo_due = name
        if self.shown != "upper":
            self._show_role("upper")
        self._photograph_well()

    def _photograph_well(self) -> None:
        """The well's photo, once the upper camera is open after a
        deposit, saved under the name its row has; then the microscope
        shown again for the next cuboid."""
        if (self._photo_due is None or self._photographing is not None
                or self._opening is not None or self.camera is None
                or self.role != "upper"):
            return
        name, self._photo_due = self._photo_due, None
        camera, path = self.camera, self._frames_folder() / name

        def take():
            frame = camera.read_after(time.monotonic(), skip=2, timeout=10.0)
            path.parent.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".png", frame)
            if not ok:
                raise OSError("the photo could not be encoded")
            path.write_bytes(data.tobytes())
            return path

        worker = Worker(take, background=True, what="photographing the well")
        worker.finished.connect(self._photographed)
        worker.failed.connect(self._photo_failed)
        self._photographing = worker
        worker.start()

    def _photographed(self, path) -> None:
        self._photographing = None
        log.info("the well's photo: %s", path)
        self._show_role("microscope")
        self._advance("deposit")
        self._refresh()

    def _photo_failed(self, reason: str) -> None:
        self._photographing = None
        log.warning("the well's photo was not taken: %s", reason)
        self.refuse(f"The well's photo was not taken: {reason}")
        self._show_role("microscope")
        self._advance("deposit")
        self._refresh()

    def _picked_up(self, name: str) -> None:
        """Picked: the cuboid counted out of the slice. Not checked, or
        anything else: said in a box, picking paused for the operator."""
        verdict = self.rig.pick_verdict
        self._carrying = name
        self._cut_cell = None
        self._drag_shift_px = None
        held = self.state.slice_overview
        if verdict is not None and verdict.kind == check.PICKED:
            if held is not None and name not in held.picked:
                held.picked.append(name)
                if self._chosen_cell == name:
                    self._chosen_cell = None
                self.rig._save()
            self._advance("pick")
            return
        self._halt()
        words = ("Not checked: no picture before the cut. Look at the slice."
                 if verdict is None else verdict.said)
        box = QMessageBox(QMessageBox.Icon.Information, "Check the slice",
                          words, QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()
        self._pick_notice = box

    def _skip_target(self) -> None:
        target = self._next_target()
        if target is None:
            return
        self.state.slice_overview.skipped.append(target.name)
        if self._chosen_cell == target.name:
            self._chosen_cell = None
        self.rig._save()
        self.tell(f"{target.name} skipped.")
        self._refresh()

    def _mark_empty(self, u: float, v: float) -> None:
        """Mark empty: the cell clicked counted as no cuboid, or again as
        one."""
        held = self.state.slice_overview
        if held is None or not isinstance(self._grid, Grid):
            return
        point = np.array((u, v), np.float32)
        for cell in self._grid.cells:
            name = self._names.get(cell.name)
            outline = np.asarray(cell.corners, np.float32)
            if name and cv2.pointPolygonTest(outline, tuple(point),
                                             False) >= 0:
                if name in held.skipped:
                    held.skipped.remove(name)
                    self.tell(f"{name}: a cuboid.")
                else:
                    held.skipped.append(name)
                    self.tell(f"{name}: empty.")
                self.rig._save()
                self._refresh()
                return

    def _continue_picking(self) -> None:
        """Continue: which well the cuboids go on into, asked now."""
        if self._must_calibrate:
            self.refuse("The dish may have moved. Dish calibration first.")
            return
        chosen = self._chosen_plate()
        if chosen is None:
            self.refuse("Put a plate on the deck first.")
            return
        slot, _labware_id, definition = chosen
        placed = self.rig.placement(int(slot), definition)
        wells = list(definition.wells)
        start = (placed.next_well if not placed.full
                 and placed.next_well in wells else wells[0])
        held = self.state.slice_overview
        gone = set(held.picked) | set(held.skipped) if held else set()
        cells = sorted((name for name in self._names.values()
                        if name not in gone), key=picking.row_col)
        if not cells:
            self.refuse("Find the grid here first.")
            return
        target = self._next_target()
        dialog = _ContinueDialog(cells, target.name if target else None,
                                 wells, start, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        cell, well = dialog.choice()
        self._chosen_cell = cell
        self.rig.start_from(int(slot), definition, well)
        self.wells.choose(slot, well)
        self.tell(f"Next {cell} into {well}. Picking itself is not built "
                  "yet.")
        self._refresh()

    def _enter_manual(self) -> None:
        """Manual, from any page; from Picking the microscope's picture
        kept, to be looked at again when Picking is shown next."""
        if self.step == "manual":
            return
        if self._moving is not None:
            self.refuse("Finish or cancel moving the dish first.")
            return
        self._manual_return = self.step
        self.manual_back.setText(f"Back to {TITLES[self.step]}")
        self.manual_line.setVisible(self.step == "picking"
                                    or self._manual_pending)
        if self.step != "picking":
            self._show_step("manual")
            return
        self._manual_pending = True
        frame = None
        if self._microscope_shown() and self.camera is not None:
            ok, read = self.camera.read()
            frame = read.copy() if ok and read is not None else None
        if not self._must_calibrate:
            grid = self._grid if isinstance(self._grid, Grid) else None
            self._manual_from = (
                (grid, frame) if grid is not None and frame is not None
                else self._known)
        self._show_step("manual")

    def _leave_manual(self) -> None:
        """Back to the page Manual was opened from (Picking: its picture
        looked at again, `_show_step`)."""
        self._show_step(self._manual_return, force=True)

    def _check_after_manual(self) -> None:
        if (not self._manual_check_due or self._manual_check is not None
                or self._opening is not None or self.camera is None
                or not self._microscope_shown()):
            return
        self._manual_check_due = False
        before = self._manual_from
        if before is None or self._must_calibrate:
            self._must_calibrate = True
            self._refresh()
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self._must_calibrate = True
            self._refresh()
            return
        now = frame.copy()
        mm_per_px = self._grid_settings()[0]
        search = OVERLAP_SEARCH_MM / mm_per_px

        def look():
            try:
                overlap = match_overlap(before[1], now, (0.0, 0.0), search)
            except NotFound:
                return False
            return math.hypot(*overlap.shift) <= MANUAL_MOVED_PX

        worker = Worker(look, background=True, what="checking the picture")
        worker.finished.connect(self._manual_checked)
        worker.failed.connect(lambda _reason: self._manual_checked(False))
        self._manual_check = worker
        self._refresh()
        worker.start()

    def _manual_checked(self, still: bool) -> None:
        self._manual_check = None
        if still:
            self._manual_from = None
        else:
            self._must_calibrate = True
            self._names = {}
            self.tell("The picture changed. Dish calibration first.")
        self._refresh()

    def _left_in_middle(self) -> int:
        held = self.state.slice_overview
        if held is None or not isinstance(self._grid, Grid):
            return 0
        gone = set(held.picked) | set(held.skipped)
        return sum(1 for cell in self._grid.cells
                   if self._names.get(cell.name) not in (None, *gone)
                   and picking.in_area(cell, self._size()))

    def _show_picking(self, free: bool) -> None:
        held = self.state.slice_overview
        if self._manual_check is not None:
            words = "Checking the picture…"
        elif self._must_calibrate:
            words = "The dish may have moved. Dish calibration first."
        elif not self._names:
            words = "Paused. Find the grid here."
        else:
            words = "Paused."
        self.picking_line.setText(words)
        self.heights_banner.setVisible(not surface.all_measured(self.state))
        choice = self._choice()
        target = self._next_target()
        left = self._left_in_middle()
        if not self._names or self._must_calibrate:
            self.target_line.setText("")
        elif self._blades_mounted_otherwise():
            self.target_line.setText("The blades do not point left and up. "
                                     "Check the tool.")
        elif target is not None:
            sides = ("chosen" if target.touching < 0 else
                     f"{target.touching} side"
                     f"{'' if target.touching == 1 else 's'} touching")
            self.target_line.setText(f"Next: {target.name} · {sides} · "
                                     f"{left} left in the middle")
        elif not left:
            self.target_line.setText("The middle is done. Dish calibration "
                                     "next.")
        else:
            self.target_line.setText(
                f"{choice.why} Choose the next in Continue."
                if choice is not None else "")
        chosen = self.wells.chosen()
        if chosen is None:
            self.place_line.setText("No plate on the deck.")
        else:
            slot, definition = chosen[0], chosen[2]
            placed = self.rig.placement(int(slot), definition)
            self.place_line.setText(
                f"Plate in slot {slot} · full" if placed.full else
                f"Plate in slot {slot} · next well {placed.next_well}")
        checking = self._manual_check is not None
        self.find_here.setEnabled(self._microscope_shown()
                                  and self._gridding is None
                                  and not self._must_calibrate)
        self.skip_button.setEnabled(target is not None)
        self.cut_button.setEnabled(free and not checking
                                   and not self._must_calibrate
                                   and not self._cut_refusal(target))
        self.drag_button.setEnabled(free and not checking
                                    and not self._drag_refusal())
        self.pick_button.setEnabled(free and not checking
                                    and not self._pick_refusal())
        self.wash_button.setEnabled(free and self._counting is None
                                    and not self._wash_refusal())
        self.deposit_button.setEnabled(free and self._photographing is None
                                       and not self._deposit_refusal())
        self._show_mode(free and self._counting is None
                        and self._photographing is None)
        self.plate_cal_button.setEnabled(not checking)
        self.dish_cal_button.setEnabled(
            free and not checking and self._moving is None
            and self._microscope_shown()
            and (bool(self._names) or self._must_calibrate))
        self.manual_button.setEnabled(not checking)
        self.continue_button.setText("Continue" if held is not None
                                     and (held.picked or held.skipped)
                                     else "Start")
        self.continue_button.setEnabled(
            not checking and not self._must_calibrate
            and chosen is not None)
        self.plate_back.setEnabled(self._numbered())
        self.plate_retract.setEnabled(self.rig.ready
                                      and not self.rig.lease.busy)

    def _picking_marks(self) -> list:
        """The cells marked empty crossed, and the cuboid next ringed."""
        marks = []
        held = self.state.slice_overview
        if held is not None and isinstance(self._grid, Grid):
            skipped = set(held.skipped)
            for cell in self._grid.cells:
                if self._names.get(cell.name) in skipped:
                    c = np.rint(cell.corners).astype(np.int32)
                    for ends in (c[[0, 2]], c[[1, 3]]):
                        marks.append(overlays.Polyline(
                            points=ends, closed=False, color=PICK_COLOR))
        target = self._next_target()
        if target is not None:
            marks.append(overlays.Polyline(
                points=np.rint(target.cell.corners).astype(np.int32),
                closed=True, color=TARGET_COLOR, thickness=4))
        return marks

    def _show_move_page(self, free: bool) -> None:
        phase = ("rise", "move", "upper", "micro").index(self._moving) - 1
        for n, line in enumerate(self.move_step_lines):
            line.setEnabled(n == phase)
        if self._moving == "move":
            turn = self._move_turn
            if turn is not None:
                words = f"Cuts at {turn:+.1f}° to the grid."
                if self._turned_too_far():
                    words = f"Cuts at {turn:+.1f}°: turn the dish back."
                self.move_line.setText(words)
            elif self._move_seen:
                self.move_line.setText("Cuts not seen.")
        self.finish_move.setEnabled(self._moving == "move" and free
                                    and not self._turned_too_far())
        self.cancel_move.setEnabled(self._moving == "move")
        self.dish_overview_switch.setEnabled(
            self._moving == "move" and (free or self._blend_wanted)
            and self.state.slice_overview is not None
            and self.state.overview_pose is not None)
        self.dish_opacity.setEnabled(isinstance(self.view._camera, Blended))

    def _show_overview_card(self, free: bool) -> None:
        state = self.state
        pose = state.overview_pose
        floor = (f"over the dish, tool's end from Z "
                 f"{self.rig.overview_floor():.1f}")
        self.overview_pose_line.setText(
            "Overview position: not saved, Go there goes to the "
            f"calibration's X Y at the top · {floor}" if pose is None else
            "Overview position: X {:.2f}  Y {:.2f}  Z {:.2f}".format(*pose)
            + f" · {floor}")
        self.overview_save.setEnabled(free)
        self.overview_go.setEnabled(
            free and (pose is not None or self.rig.dish_center() is not None))
        match = state.overview_match
        if self._matching is None:
            if match is None:
                self.match_line.setText("Microscope not matched.")
            else:
                when = match.measured_at
                date = when.astimezone().strftime("%d %b") if when else "?"
                self.match_line.setText(
                    f"Microscope matched {date} · turned "
                    f"{match.turn_deg:+.1f}° · scale {match.scale:.3f}")
        held = state.slice_overview
        if self._overviewing is not None:
            self.slice_line.setText("Taking the overview…")
        elif held is None:
            self.slice_line.setText("No overview of this slice.")
        else:
            words = (f"First overview {held.taken_at.astimezone():%H:%M}"
                     f" · {'numbered' if held.lattice else 'not numbered'}")
            if held.moves:
                words += f" · moved {held.moves}×"
            self.slice_line.setText(words)
        self.take_overview.setEnabled(
            self._overviewing is None and self.role == "upper"
            and self.camera is not None and pose is not None
            and held is None)
        self.match_button.setEnabled(
            self._matching is None and self._microscope_shown()
            and held is not None)
        self.retake_overview.setEnabled(
            self._overviewing is None and self.role == "upper"
            and self.camera is not None and pose is not None
            and held is not None)
        self.overview_switch.setEnabled(held is not None)
        self.overview_opacity.setEnabled(
            isinstance(self.view._camera, Blended))
        self.new_slice_button.setEnabled(held is not None)

    # -- what is shown -------------------------------------------------------

    def _map_line(self) -> str:
        pixel_map = self._microscope_map()
        if pixel_map is None:
            return "Not calibrated."
        when = self.state.map_measured_at
        date = when.astimezone().strftime("%d %b %H:%M") if when else "?"
        line = f"Calibrated {date} · {pixel_map.mm_per_px * 1000:.2f} µm/px"
        z = self.state.map_z_mm
        return line if z is None else f"{line} · Z {z:.2f}"

    def _lower_map_line(self) -> str:
        pixel_map = self.rig.lower_map()
        if pixel_map is None:
            return "Lower camera: not calibrated."
        when = self.state.lower_map_measured_at
        date = when.astimezone().strftime("%d %b %H:%M") if when else "?"
        z = self.state.lower_map_z_mm
        return (f"Lower camera: calibrated {date} · "
                f"{pixel_map.mm_per_px * 1000:.2f} µm/px"
                + ("" if z is None else f" · Z {z:.2f}"))

    def _show_marks(self, pixel_map) -> None:
        if self.overview_switch.isChecked():
            self.view.set_overlay_items(self._overview_marks())
            return
        if self._moving == "move" and self._microscope_shown():
            # The grid before: the cuts kept along it by hand; and Show grid
            # angle's, the blade's lines with it.
            marks = grid_marks(self._before[0], color=BEFORE_COLOR)
            if self._showing_grid_angle():
                marks.extend(blade_marks(self._size(),
                                         self.state.blade_across_px,
                                         self.state.blade_up_px))
                marks.extend(grid_marks(self._angle_grid
                                        if isinstance(self._angle_grid, Grid)
                                        else None))
            self.view.set_overlay_items(marks)
            return
        marks = []
        if pixel_map is not None and self._pose is not None:
            u, v = pixel_map.pixel(*self._pose[:2])
            marks.append(overlays.Circle(center=(int(u), int(v)), radius=14,
                                         color=(0, 255, 0), thickness=2))
        if self._target is not None:
            u, v = self._target
            marks.append(overlays.Circle(center=(int(u), int(v)), radius=5,
                                         color=(0, 0, 255), fill=True))
        if self._aligning():
            marks.extend(alignment_marks(self._size(), self._found))
        if self._showing_grid_angle():
            marks.extend(blade_marks(self._size(), self.state.blade_across_px,
                                     self.state.blade_up_px))
            marks.extend(grid_marks(self._angle_grid
                                    if isinstance(self._angle_grid, Grid)
                                    else None, color=BEFORE_COLOR))
        if self._microscope_shown():
            held = self.state.slice_overview
            if held is not None and held.lattice is not None:
                marks.extend(pick_marks(self._size()))
            marks.extend(grid_marks(self._grid if isinstance(self._grid, Grid)
                                    else None, self._names))
            if self.step == "picking":
                marks.extend(self._picking_marks())
        elif self.role == "lower" and self.camera is not None:
            marks.extend(self._wash_marks())
        self.view.set_overlay_items(marks)

    # -- the grid's angle against the blade ----------------------------------

    def _showing_grid_angle(self) -> bool:
        return self.grid_angle_switch.isChecked() and self._microscope_shown()

    def _say_grid_angle(self, words: str) -> None:
        """Show grid angle's line, on the Grid card and the Dish page."""
        self.grid_angle_line.setText(words)
        self.dish_grid_angle_line.setText(words)

    def _grid_angle_toggled(self, on: bool) -> None:
        """On, the cuts are looked for on the live microscope and drawn,
        with the blade's two directions; off, nothing of it is left. The
        Dish page's twin follows."""
        twin = self.dish_grid_angle_switch
        if twin.isChecked() != on:
            twin.blockSignals(True)
            twin.setChecked(on)
            twin.blockSignals(False)
        if on:
            self._angle_timer.start()
            self._look_for_grid_angle()
        else:
            self._angle_timer.stop()
            self._angle_grid = None
            self._say_grid_angle("")
        self._show_marks(self._microscope_map() if self._microscope_shown()
                         else None)

    def _look_for_grid_angle(self) -> None:
        """The cuts in the latest frame, off the GUI thread: one look at a
        time, the next on the frame shown then."""
        if self._angle_looking is not None:
            if not self._angle_looking.done():
                return
            try:
                self._angle_grid = self._angle_looking.result()
            except Exception as exc:                  # noqa: BLE001
                log.warning("looking for the grid's angle: %s", exc)
                self._angle_grid = None
            self._angle_looking = None
            if self._showing_grid_angle():
                self._say_grid_angle(grid_angle_words(
                    self._angle_grid, self.state.blade_across_px,
                    self.state.blade_up_px))
                self._show_marks(self._microscope_map())
        if not self._showing_grid_angle():
            if self.grid_angle_switch.isChecked():
                self._say_grid_angle("Switch to the microscope.")
            return
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return
        frame = frame.copy()
        pixel_map = self._microscope_map()
        mm_per_px = (pixel_map.mm_per_px if pixel_map is not None
                     else BENCH_MM_PER_PX)
        pitch, corner = self.state.cuboid_mm, self.state.grid_corner_deg

        def look():
            try:
                return find_grid(frame, pitch, corner, mm_per_px)
            except GridNotFound:
                return None

        self._angle_looking = self._angle_finder.submit(look)

    # -- aligning the blade by hand ------------------------------------------

    def _aligning(self) -> bool:
        return self.align_switch.isChecked() and self._microscope_shown()

    def _align_toggled(self, on: bool) -> None:
        """On, the long cross takes the short one's place; off, the short
        one is as it was."""
        if on:
            self._crosshair_before = self.view.crosshair
            self.view.crosshair = False
            self._align_timer.start()
            self._align_limit.start()
            self._look_for_blade()
        else:
            self._align_timer.stop()
            self._align_limit.stop()
            self.view.crosshair = self._crosshair_before
            self._found = None
            self.align_line.setText("")
        self._show_marks(self._microscope_map() if self._microscope_shown()
                         else None)

    def _ask_by_hand(self, words: str) -> None:
        """An automatic measurement stopped for the operator's hand: said in
        a box, not modal, so nothing waits on it."""
        box = QMessageBox(QMessageBox.Icon.Information, "Adjust by hand",
                          words, QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()
        self._hand_notice = box

    def _align_too_long(self) -> None:
        """Five minutes on: off, and said in a box over the window, not
        modal to the program, so nothing waits on it."""
        self.align_switch.setChecked(False)
        notice = QMessageBox(QMessageBox.Icon.Information, "Align the blade",
                             ALIGN_OFF_WORDS, QMessageBox.StandardButton.Ok,
                             self)
        notice.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        notice.open()
        self._align_notice = notice

    def _look_for_blade(self) -> None:
        """The corner found in the latest frame, off the GUI thread: one
        look at a time, the next one on the frame shown then."""
        if self._finding is not None:
            if not self._finding.done():
                return
            try:
                self._found = self._finding.result()
            except Exception as exc:                  # noqa: BLE001
                log.warning("looking for the blade: %s", exc)
                self._found = None
            self._finding = None
            if self._aligning():
                self.align_line.setText(alignment_words(self._size(),
                                                        self._found))
                self._show_marks(self._microscope_map())
        if not self._aligning():
            return
        ok, frame = self.camera.read()
        if ok and frame is not None:
            self._finding = self._finder.submit(find_corner, frame)

    def _show_deck(self) -> None:
        """What depends on the labware's definitions, read from disk: only
        when the deck or the tip changed, not at each jog step."""
        rig, state = self.rig, self.state
        shown = (rig.ready, rig.tip.slot, tuple(sorted(
            (slot, entry.labware_id) for slot, entry in rig.labware.items())),
            tuple(state.platform_slots),
            tuple(slice_deck.slot_of(state, d) for d in slice_deck.DEVICES))
        if shown == self._deck_shown:
            return
        self._deck_shown = shown
        self.wells.set_plates(rig.plates() if rig.ready else [])
        self.gauge.set_capacity(rig.tip_capacity)
        self.deck.set_tiles(self._deck_tiles())

    def _deck_tiles(self) -> list[DeckTile]:
        """Each slot: the device standing there, else the labware the robot
        holds, the manual tip's rack left out (it stands in the air); a
        platform said under it."""
        rig, state = self.rig, self.state
        tiles = []
        for slot in slice_deck.SLOTS:
            on_platform = slot in state.platform_slots
            note = "On a platform" if on_platform else ""
            device = slice_deck.device_in(state, slot)
            entry = rig.labware.get(str(slot))
            if device is not None:
                tiles.append(DeckTile(slot, name=slice_deck.NAMES[device],
                                      kind="dish", note=note))
                continue
            if entry is None or manual_tip.is_manual(entry.load_name):
                tiles.append(DeckTile(slot, platform="Platform"
                                      if on_platform else ""))
                continue
            try:
                definition = rig.definition(entry.load_name)
            except LabwareError:
                tiles.append(DeckTile(slot, name=entry.load_name, note=note))
                continue
            tiles.append(DeckTile(slot, name=definition.display_name,
                                  kind=kind(definition),
                                  facts=facts(definition), note=note))
        tiles.append(DeckTile(slice_deck.TRASH_SLOT, kind="trash"))
        return tiles

    def _tip_words(self) -> str:
        """The tip on, as the robot holds it: "Manual tip on · 47.60 mm"."""
        tip = self.rig.tip
        entry = self.rig.labware.get(tip.slot or "")
        name = ("Manual tip" if entry and manual_tip.is_manual(entry.load_name)
                else f"Tip {tip.well or ''}".strip())
        if tip.length is None:
            return f"{name} on."
        return f"{name} on · {tip.length:.2f} mm"

    def _refresh(self) -> None:
        rig = self.rig
        free = rig.ready and not rig.lease.busy
        tip_on = rig.tip.attached is True
        reason = rig.lease.holder or self._robot_word
        self.robot_line.setText(self._robot_word)
        self.home_button.setEnabled(rig.api is not None
                                    and not rig.lease.busy)
        self.stop_button.setEnabled(self._worker is not None)
        # The robot's answer, not the click: it is what the button shows.
        self.light_button.setChecked(rig.lights is True)
        self.light_button.setEnabled(rig.lights is not None
                                     and self._lighting is None)
        self.pad.set_enabled_reason(free, "" if free else reason)

        self._show_deck()
        for button in (self.heights_save, self.calibrate_button,
                       self.save_sample_button):
            button.setEnabled(free)
        # Told only while the robot knows there is no tip; ejected only
        # while it knows there is one.
        self.manual_tip_button.setEnabled(free and rig.tip.attached is False)
        for button in (self.drop_button, self.trash_button,
                       self.aspirate_button, self.blow_button):
            button.setEnabled(free and tip_on)
        self.dispense_button.setEnabled(
            free and tip_on and self.state.in_tip_ul > 0)
        self.return_button.setEnabled(free and rig.aspirated_at is not None)
        self.sample_button.setEnabled(free and self.state.sample is not None)
        self.frame_button.setEnabled(self.camera is not None)
        # A run reads the microscope (the calibration): no switch under it.
        switchable = not rig.lease.holding_run
        for role, button in self.role_buttons.items():
            button.setChecked(role == self.shown)
            button.setEnabled(switchable)
        for chooser in self.devices.values():
            chooser.setEnabled(switchable)
        self.calibrate_button.setEnabled(
            free and (self._microscope_shown() or (
                self.camera is not None and self.role == "lower")))
        self.focus_button.setEnabled(free and self._microscope_shown())
        mapped = self._microscope_map() is not None
        self.axis_button.setEnabled(free and self._microscope_shown() and mapped
                                    and rig.tip.attached is False)
        self.needle_button.setEnabled(free and self._microscope_shown()
                                      and mapped and bool(rig.tip.attached))
        self.align_switch.setEnabled(self._microscope_shown())
        self.find_grid_button.setEnabled(self._microscope_shown()
                                         and self._gridding is None)
        self.grid_hint.setText(
            "" if self._microscope_shown()
            else "Switch to the microscope to find the grid.")
        self.use_corner_button.setEnabled(self._gridding is None and
                                          self._measured_corner() is not None)
        self.clear_grid_button.setEnabled(self._grid is not None)
        self._show_picking(free)
        if self._moving is not None:
            self._show_move_page(free)
        self._show_overview_card(free)

        self.tip_line.setText(
            "" if not rig.ready else
            ("Tip state unknown." if rig.tip.attached is None else
             self._tip_words() if tip_on else "No tip on."))
        sample = self.state.sample
        self.sample_line.setText(
            "Sample: not set." if sample is None else
            "Sample: X {:.2f}  Y {:.2f}  Z {:.2f}".format(*sample))
        self.map_line.setText(f"{self._map_line()}\n{self._lower_map_line()}")
        axis, needle, points = self._tool_lines()
        self._show_surface(free, tip_on)
        self._show_alignment()
        holder = tool.points(self.state).holder
        self.use_holder.setEnabled(holder is not None)
        self.holder_line.setText(
            "Holder: not measured." if holder is None else
            "Holder from the axis: X {:+.2f}  Y {:+.2f}".format(*holder))
        self.axis_line.setText(axis)
        self.needle_line.setText(needle)
        self.points_line.setText(points)

        self.gauge.set_volume(self.state.in_tip_ul)
        if self._pose is None:
            self.view.set_position([])
        else:
            self.view.set_position(
                [f"{name} {value:.2f}"
                 for name, value in zip("XYZ", self._pose)])
        self._show_marks(self._microscope_map() if self._microscope_shown()
                         else None)
        self.address_save.setEnabled(not rig.lease.busy)
        self._show_steps()

    def closeEvent(self, event) -> None:
        if self.rig.lease.busy:
            self.refuse("The robot is still working. Stop it first.")
            event.ignore()
            return
        self._keep_fields()
        self.rig._save()
        self._monitor.stop()
        self._align_timer.stop()
        self._align_limit.stop()
        self._move_timer.stop()
        if self._match_dialog is not None:
            self._match_dialog.close()
        self._finder.shutdown(wait=False, cancel_futures=True)
        self._angle_finder.shutdown(wait=False, cancel_futures=True)
        for worker in (self._looking, self._reading, self._opening,
                       self._lighting, self._gridding, self._overviewing,
                       self._matching, self._move_look, self._move_work,
                       self._manual_check):
            if worker is not None:
                worker.wait(3000)
        if self.camera is not None:
            self.camera.close()
        super().closeEvent(event)

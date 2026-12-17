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
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup,
                               QDialog, QDialogButtonBox, QFileDialog,
                               QGridLayout, QHBoxLayout, QInputDialog,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import paths
from ..config.labware import LabwareError
from ..gui import keys as key_actions
from ..gui.labware_kinds import catalogue, facts, kind
from ..gui.theme import COLORS, SPACING
from ..gui.theme.icons import icon
from ..gui.theme.factory import (card, danger_button, heading, labeled,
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
from . import (address, calibration, cameras, manual_tip, plate, steps,
               surface, tool)
from .corner import Corner, find_corner
from .limits import NeedsHand
from . import deck as slice_deck
from .cameras import NAMES, ROLES
from .mock import DEVICES as MOCK_DEVICES
from .mock import open_mock_camera
from .rig import RESOLUTION, Rig, SliceRefused
from .steps import OPTIONAL, STEPS, TITLES, Facts

__all__ = ["SliceWindow"]

log = logging.getLogger(__name__)

SIDE_WIDTH = 440
LOOK_MS = 3000
SECOND_STOP_S = 10.0
FREQUENT = ("opentrons_96_tiprack_300ul", "corning_96_wellplate_360ul_flat",
            "corning_24_wellplate_3.4ml_flat",
            "corning_384_wellplate_112ul_flat", "vwr_96_tiprack_200ul_xl")
DEFAULT_FOLDER = "slices"
OWN_KEYS = (("B", "Blow out", "_blow_out"),
            ("R", "Return over the aspirate point", "_return"),
            ("G", "Go to the well", "_go_to_well"),
            ("S", "Save frame", "_save_frame"))
MOUSE_HELP = ("Click   tool goes there", "Right-click   go to sample",
              "Wheel   zoom", "Middle drag   pan", "Double-click   fit")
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
# A Dispense this near where Go to the well left the tool fills that well.
AT_WELL_MM = 0.5
# Left on, it turns itself off after this: it looks at every frame.
ALIGN_LIMIT_MS = 5 * 60 * 1000
ALIGN_OFF_WORDS = ("Align the blade was on for 5 minutes and is now off. "
                   "Turn it on again to go on.")
CROSS_COLOR = (0, 215, 255)          # amber
BLADE_COLOR = (255, 0, 255)          # magenta
ON_THE_MIDDLE_PX = 3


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
LOOK_HELP = MOUSE_HELP[1:]
# A frame's file name starts with its camera's word; the microscope's
# keeps "frame", as before there were three.
FRAME_WORDS = {"microscope": "frame", "upper": "upper", "lower": "lower"}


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
        self._opening = None
        self._opening_for: tuple | None = None
        self._looking = None
        self._reading = None
        self._lighting = None
        self._then = None
        self._deck_shown = None
        self._stopped_at: float | None = None
        self._robot_word = "Connecting to the robot…"
        self._pose: tuple | None = None
        self._target: tuple | None = None
        # The surface measured on Heights, and the stage lowering the tool
        # (`surface.STAGES`), None until it is over the surface.
        self._surface_device = slice_deck.MICROSCOPE
        self._stage: int | None = None
        # The well Go to the well reached: (slot, well, x, y), so that a
        # Dispense there fills it.
        self._at_well: tuple | None = None

        self.view = CameraView()
        self.view.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.view.set_mouse_help(MOUSE_HELP)
        self.view.clicked.connect(self._picture_clicked)
        self.view.right_clicked.connect(lambda _u, _v: self._to_sample())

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
                 "work": (self._liquid_card, self._well_card,
                          self._frames_card)}
        for step in STEPS:
            self.side.addWidget(self._page(step, cards[step]))

        self.step_bar = StepBar([TITLES[step] for step in STEPS])
        self.step_bar.clicked.connect(lambda n: self._show_step(STEPS[n]))
        self.footer = Footer()
        self.footer.back_clicked.connect(lambda: self._step_by(-1))
        self.footer.next_clicked.connect(lambda: self._step_by(1))

        central = QWidget()
        frame = QVBoxLayout(central)
        frame.setContentsMargins(0, 0, 0, 0)
        frame.setSpacing(0)
        frame.addWidget(self.step_bar)
        frame.addWidget(FeedRow(self.view, self.side), 1)
        frame.addWidget(self.footer)
        self.setCentralWidget(central)
        self.step: str = STEPS[0]
        self._step_chosen = False
        self._navigation: tuple | None = None
        self._bind_keys()
        QApplication.instance().focusChanged.connect(self._focus_moved)

        self._found: Corner | None = None
        self._finding: Future | None = None
        self._finder = ThreadPoolExecutor(1, thread_name_prefix="blade")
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
                     surfaces_measured=surface.all_measured(self.state))

    def _show_step(self, step: str) -> None:
        self._step_chosen = True
        self.step = step
        self.side.setCurrentWidget(self.pages[step])
        self._refresh()

    def _step_by(self, delta: int) -> None:
        index = STEPS.index(self.step) + delta
        if 0 <= index < len(STEPS):
            self._show_step(STEPS[index])

    def _meet_need(self, step: str) -> None:
        """The banner's button: to the step that meets the need."""
        where = steps.state(step, self._facts()).need_step
        if where:
            self._show_step(where)

    def _show_steps(self) -> None:
        """Each step's mark, the banner of the shown one's need, and Next.
        Until a step is chosen, the first not done is shown."""
        facts = self._facts()
        if not self._step_chosen:
            self.step = steps.first_open(facts)
            self.side.setCurrentWidget(self.pages[self.step])
        states = {step: steps.state(step, facts) for step in STEPS}
        self.step_bar.set_state(STEPS.index(self.step),
                                [states[step].done for step in STEPS])
        for step, state in states.items():
            banner = self.page_banners[step]
            banner.setVisible(bool(state.need))
            if state.need:
                banner.set_text(state.need)
                banner.go.setText(f"Go to {TITLES[state.need_step]}")
            self.page_bodies[step].setEnabled(not state.need)
        current = states[self.step]
        last = self.step == STEPS[-1]
        # Laid out again only when it changed: this runs at each pose read.
        navigation = (self.step != STEPS[0], not last,
                      current.done or self.step in OPTIONAL)
        if navigation != self._navigation:
            self._navigation = navigation
            self.footer.set_navigation(back=navigation[0], next=navigation[1],
                                       next_enabled=navigation[2])
        self.footer.set_reason(
            "" if current.done or last
            else current.need or ("" if self.step in OPTIONAL
                                  else current.todo))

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
        """Which attached device each camera is."""
        box = card(self)
        box.layout().addWidget(heading("Cameras", 3, box))
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.devices = {}
        for row, role in enumerate(ROLES):
            grid.addWidget(QLabel(NAMES[role], box), row, 0)
            chooser = select(box)
            chooser.activated.connect(
                lambda _index, r=role: self._device_chosen(r))
            grid.addWidget(chooser, row, 1)
            self.devices[role] = chooser
        box.layout().addLayout(grid)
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
        rows = [("Platform, mm", self.platform_height)] + [
            (f"{slice_deck.NAMES[device]} surface, mm", field)
            for device, field in self.surface_fields.items()]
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
        for device in slice_deck.DEVICES:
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
        self.touch_button = primary_button("It touches", box)
        self.touch_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.touch_button.clicked.connect(self._touches)
        steps_row.addWidget(self.touch_button)
        column.addLayout(steps_row)
        return box

    def _choose_surface(self, device: str) -> None:
        if device != self._surface_device:
            self._surface_device = device
            self._stage = None
        self._refresh()

    def _placed_surfaces(self) -> list[str]:
        return [device for device in slice_deck.DEVICES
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
        self._stage = 0

    def _surface_step(self, sign: int) -> None:
        if self._stage is None:
            return
        mm = surface.STAGES[self._stage][1]
        self._run(lambda: self.rig.step_z(sign, mm), "lowering to the surface")

    def _touches(self) -> None:
        """Up by this stage's step and on to the next; Save surface at the
        last."""
        if self._stage is None:
            return
        if self._stage < len(surface.STAGES) - 1:
            mm = surface.STAGES[self._stage][1]
            self._run(lambda: self.rig.step_z(1, mm), "lowering to the surface",
                      then=self._next_stage)
            return
        self._save_surface()

    def _next_stage(self, _result) -> None:
        if self._stage is not None:
            self._stage = min(self._stage + 1, len(surface.STAGES) - 1)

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
        if self._stage is None:
            return line, "Move the tool over it first."
        title, mm = surface.STAGES[self._stage]
        last = self._stage == len(surface.STAGES) - 1
        return line, (f"{self._stage + 1}. {title}: {mm:g} mm steps. Lower "
                      f"until the tool touches." +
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
        last = self._stage == len(surface.STAGES) - 1
        self.touch_button.setText("Save surface" if last else "It touches")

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
        self.offsets[2].setToolTip("Go to the well's height over the rim, "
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
        column.addLayout(holder)
        row = QHBoxLayout()
        self.replaced_button = secondary_button("Plate replaced…", box)
        self.replaced_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.replaced_button.clicked.connect(self._plate_replaced)
        row.addWidget(self.replaced_button)
        row.addStretch(1)
        self.well_button = secondary_button("Go to the well (G)", box)
        self.well_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.well_button.clicked.connect(self._go_to_well)
        row.addWidget(self.well_button)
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
        self._worker = worker
        self._then = then
        self._stopped_at = None
        worker.start()
        self._refresh()
        return True

    def _job_ended(self) -> None:
        self._worker = None
        self._then = None
        self._stopped_at = None
        api = self.rig.api
        if api is not None:
            api.hold.clear()

    def _job_done(self, result) -> None:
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
        self._job_ended()
        self._target = None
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
        worker = self._worker
        if worker is None:
            return
        now = time.monotonic()
        if (self._stopped_at is not None
                and now - self._stopped_at <= SECOND_STOP_S):
            self.rig.api.hold.set()
            self.refuse("Robot held until the job ends.")
            return
        self._stopped_at = now
        worker.request_cancel()
        self.tell("Stopping…")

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
        self._run(lambda: self.rig.mark_corner(int(slot), definition, which),
                  "aligning the plate")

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
        """A Dispense where Go to the well left the tool fills that well:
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
        self.well_button.setEnabled(movable and fit is not None
                                    and not held.full)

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
        self.setFocus()
        if not self._microscope_shown():
            return
        device, size = self.device, self._size()
        if self._run(lambda: self.rig.to_pixel(device, size, u, v),
                     "moving the tool"):
            self._target = (u, v)

    def _calibrate(self) -> None:
        if not self._microscope_shown():
            self.refuse("Show the microscope first.")
            return
        self._target = None
        self._run(self.rig.calibrate, "calibrating", run=True,
                  camera=self.camera, device=self.device,
                  spacing_mm=calibration.SPACING_MM)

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

        def opened():
            if old is not None:
                old.close()
            camera = (open_mock_camera(role, name, robot) if mock
                      else cameras.open_camera(role, name))
            return role, name, camera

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
        # Another camera chosen while this one opened.
        if (role != self.shown
                or name != cameras.device_of(self.state, self.shown)):
            self._open_shown()
            return
        self._refresh()

    def _camera_failed(self, reason: str) -> None:
        self._opening = None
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

    def _show_marks(self, pixel_map) -> None:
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
        self.view.set_overlay_items(marks)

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
        """The tip on, as the robot holds it: "Manual tip on · 51.83 mm"."""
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
        self.calibrate_button.setEnabled(free and self._microscope_shown())
        self.focus_button.setEnabled(free and self._microscope_shown())
        mapped = self._microscope_map() is not None
        self.axis_button.setEnabled(free and self._microscope_shown() and mapped
                                    and rig.tip.attached is False)
        self.needle_button.setEnabled(free and self._microscope_shown()
                                      and mapped and bool(rig.tip.attached))
        self.align_switch.setEnabled(self._microscope_shown())

        self.tip_line.setText(
            "" if not rig.ready else
            ("Tip state unknown." if rig.tip.attached is None else
             self._tip_words() if tip_on else "No tip on."))
        sample = self.state.sample
        self.sample_line.setText(
            "Sample: not set." if sample is None else
            "Sample: X {:.2f}  Y {:.2f}  Z {:.2f}".format(*sample))
        self.map_line.setText(self._map_line())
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
        self._finder.shutdown(wait=False, cancel_futures=True)
        for worker in (self._looking, self._reading, self._opening,
                       self._lighting):
            if worker is not None:
                worker.wait(3000)
        if self.camera is not None:
            self.camera.close()
        super().closeEvent(event)

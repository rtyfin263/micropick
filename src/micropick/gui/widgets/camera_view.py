"""A camera, on screen.

Pull, not push
--------------
A QTimer asks the camera for its latest frame thirty times a second and drops
whatever it missed. The alternative — subscribing to the grab loop and sending
each frame on as a signal — puts a 36 MB array into Qt's event queue for every
grab, and a queue is unbounded: the moment the GUI thread falls behind, memory
and latency both climb and neither comes back. `BackgroundCamera.read()`
already hands out the newest frame and nothing else, which is exactly what a
display wants, so the display asks.

Scaling happens once, in OpenCV
-------------------------------
The upper camera is 2592x1944 and the lower one 4000x3000, against a widget of
perhaps 1300 px. Handing 36 MB to QPainter with SmoothPixmapTransform on every
repaint is not a thing that runs at thirty frames a second; `cv2.resize` with
INTER_AREA is vectorised and is the right filter for a large reduction anyway.
So a frame that is more than twice too wide is reduced before it becomes a
QImage, and the result is cached: it is recomputed when a new frame arrives or
when the widget is resized, and **never in paintEvent**, which only draws.

Live and held
-------------
`live` off means the camera is not read at all and the held frame stays on
screen, unchanged. That is `PickView` from `workflows/picking`: a decision was
made on one particular picture and the overlays measured on it belong to that
picture and no other, so a display that quietly refreshed underneath them would
draw last cycle's contours over this cycle's dish.

Coordinates
-----------
`transform` maps **sensor** pixels to widget pixels, crop included. Overlays are
therefore drawn by QPainter in widget space rather than into a 36 MB array, and
they are positioned with the coordinates detection actually produced, which are
always in whole-sensor pixels — the crop is a property of the view and applies
where a person looks and nowhere else.

Zoom is a view property too
---------------------------
The wheel zooms about the cursor, the middle button drags the zoomed picture
about, and a double click resets. Panning moves the same center the wheel
does, and `_zoomed` clamps it, so the picture never leaves a gap at its
edge. Zooming changes nothing but the transform: the frame handed to
detection is the whole sensor frame as before, and at 4x on a 4000 px frame
the widget does not resample 16000 px — only the part of the frame that is
on screen is cut out and scaled to the widget, so the cost stays what the
widget's size makes it.

A click is only a click once it is not a double click
-----------------------------------------------------
`clicked` can move the robot, and the double click that resets the zoom
begins with a click. So `clicked` is sent a double-click interval after the
release, and a double click in that time cancels it: resetting the zoom
never sends the gantry anywhere.

A press on anything floating over the picture - the jog pad's card, the
TipGauge, a page's button - is that widget's, even beside its buttons: the
press is taken here and no click, right click or double click is sent for
it. A plain card ignores a press, and Qt then hands it to the parent, this
view, which would otherwise read it as a click on the picture under it. What
is painted over the picture is the same (`_chrome`): the plate, the page's
lines, the mouse row, the histogram.

A click moves the robot only through a pixel map
------------------------------------------------
A page whose click moves something says so with `set_click_to_move`: its
line in the mouse row and when it can (the profile has a pixel map). Until
it can, the row says to use the arrows instead and a left click is not
sent: before the first camera calibration a pixel has no direction on the
deck.

On the picture, small controls
------------------------------
A crosshair chip, on by default for a camera whose label does not say
"under" and off for one that does: the crosshair marks the reference pixel of
the upper camera, and on the lower camera it sits over the crosshair disc the
operator is trying to see. A camera's focus is not set here: Robot setup's
camera sheet (`pages.camera_sheet`) has the one focus row.

Another, Points, appears only while a page has marks to offer
(`set_marks_available`): the profile's saved positions drawn where they are
on the deck (`gui.position_marks`). Off by default (a page may turn the
default on, `marks_default`), and remembered per camera like the crosshair. The marks are a layer of their own, apart from
`set_overlay_items`, so a page's detections and the saved points never
overwrite each other.

And a fourth, Sizes, while a page has handed over a size histogram
(`set_histogram`, the bins of `widgets.size_histogram`): the cuboids'
diameters against the size window, small and translucent in the
bottom-left corner. Chrome like the status plate: drawn in widget pixels,
never into the frame. On by default when it appears. A page that has more to say
about the cuboids enables a chart button in the histogram's corner
(`enable_stats_button`): it toggles that page's statistics window
(`stats_toggled`), and is there only while the histogram is.

Quiet chrome (REDESIGN §3)
--------------------------
Over the picture only what is used there, in one style (the theme's
overlay) and in the same places on every feed (#109). The status plate at
the top left: a page's widget (`add_top_left_widget`: Manual Work's
TipGauge), the robot's X, Y and Z one per line (`set_position`, in a fixed
font) and the jog pad's step (`set_step_line`), a line apart, with nothing
under the plate but Manual pick Run's heights of the slot under the crosshair
(`set_height_line`). At the top right the chips and the picture button, left
of them the page's own buttons and what the page shows (`set_status`: found
counts, the marker seen). Manual pick's Run has a row of its own over the chips
(`add_top_row_widget`: Look at, Detect cuboids), a chip of its own
(`add_chip`: Past picks), and its lines under them. One quiet row of what the mouse does
(`set_mouse_help`) in the bottom-left corner. No camera name, slot,
resolution, crop, zoom or frame rate, and no messages: those are the
window's toast. The keys are on the jog pad (`add_corner_widget`), not in
a box here.

Saving the picture
------------------
A camera button beside the toggles writes the frame on screen to the
Images folder (`paths.images_dir`, set on the Settings page) as a PNG named
after the camera and the time. The frame as the camera delivered it: the
whole sensor, no overlay, no marks, no histogram, no crop and no zoom -
those are how it is looked at, not what was seen. A held frame is saved as
held. The writing is on a worker, since a 4000x3000 PNG is a second of
encoding, and its name is said in a toast.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFontMetrics, QPainter, QPen, QPixmap,
                           QTransform)
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton, QWidget

from ... import paths
from ...core.vision.cuboids import center_crop_box
from ..theme import (OVERLAY_BG, OVERLAY_BORDER, SIZES, mono_font,
                     overlay_button, ui_font)
from . import overlay_painter
from .frame import to_qimage
from .size_histogram import (INSIDE, INSIDE_ALPHA, OUTSIDE, OUTSIDE_ALPHA,
                             WINDOW_EDGE)
from .toast import show_toast

__all__ = ["CameraView"]

REFRESH_HZ = 30

# Reduce in OpenCV past this ratio; below it QPainter's own scaling is cheap
# enough and avoids a second resampling of an already small frame.
RESIZE_ABOVE = 2.0

# The viewport is one colour in both themes, on purpose. It is a picture frame,
# like a video player's letterbox: a light surround changes how the contents of
# a dish read, and the operator judges exposure and focus by eye through this
# widget.
BACKDROP = QColor(24, 24, 26)
CAPTION_BG = QColor(*OVERLAY_BG)
CAPTION_BORDER = QColor(*OVERLAY_BORDER)
CAPTION_FG = QColor(235, 235, 235)
CAPTION_PAD = 6
CAPTION_GAP = 6
PLATE_MARGIN = 8
PLATE_PAD = 14
WIDEST_STEP = "STEP · 0.05 mm"   # what the status plate keeps room for
# The mouse row: a gesture and what it does, split at three spaces; the
# gesture in the boxes' ink, what it does dimmer, the items apart.
MOUSE_SPLIT = "   "
MOUSE_WHAT = QColor(235, 235, 235, 170)
MOUSE_GAP = 22
# What the mouse does on any picture, until a page says otherwise; a page
# with clicks of its own puts them before ZOOM_AND_PAN.
ZOOM_AND_PAN = ("Wheel   zoom", "Middle-drag   pan")
MOUSE_HELP = (*ZOOM_AND_PAN, "Double-click   fit")
# In the click-to-move line's place while a click cannot move anything.
NO_CLICK_MOVE = "Use the arrows to move the camera."
# The axes box: arrow length, the margin around the arrows and their
# letters, and a colour per axis - red and green, as X and Y are drawn in
# most software that draws them.

# White, thin and translucent: a reference to aim with, not a mark on the
# dish. Solid red hid the few pixels it was being aimed at and read as
# one of the detection colours.
CROSSHAIR = QColor(255, 255, 255, 150)
CROSSHAIR_WIDTH = 1
CROSSHAIR_ARM = 30

DEFAULT_ASPECT = 4 / 3           # the upper camera, 2592x1944

ZOOM_MIN, ZOOM_MAX = 1.0, 16.0
ZOOM_STEP = 1.25                 # per wheel notch

# The size histogram over the picture: its box, in widget pixels.
HIST_BOX = (300, 150)

# The label of a camera whose crosshair is off unless asked for.
UNDER_WORD = "under"


class CameraView(QWidget):
    """Shows one camera. Owns no device and closes nothing."""

    frame_shown = Signal()
    # The shape of what is shown changed - another camera, another crop.
    aspect_changed = Signal()
    # A left click on the picture, in **sensor** pixels: the same
    # coordinates detection produces and `transform` maps, so a page can
    # compare a click with a detection without knowing about zoom or crop.
    # Not emitted for a click outside the picture, or on the controls that
    # sit over it - those are widgets and take their own clicks.
    clicked = Signal(float, float)
    # A left double click on the picture, in sensor pixels as `clicked`. A
    # double click is never also a click.
    double_clicked = Signal(float, float)
    # A right click on the picture, in sensor pixels as `clicked`: Manual
    # Work marks a memo point with it.
    right_clicked = Signal(float, float)
    # Another camera, or none, is now shown.
    camera_changed = Signal()
    # The "points" box was ticked or cleared.
    marks_toggled = Signal(bool)
    # A picture was saved; carries its path.
    snapshot_saved = Signal(str)
    # The chart button on the size histogram was pressed: open (True) or
    # close the page's statistics window.
    stats_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setAutoFillBackground(False)

        self._camera = None
        self._live = True
        self._raw: np.ndarray | None = None       # what is on screen, sensor sized
        self._image = None                        # the scaled QImage of it
        self._box = QRect()                       # where it goes in the widget
        self._view_size = (0, 0)                  # the cropped frame's own size
        self._transform = QTransform()
        self._dirty = False

        self._overlay: list = []
        self._overlay_layer = None                # (transform, size, dpr, pixmap)
        self._marks: list = []
        self._chrome: list[QRect] = []      # what was painted over the picture
        self._snapshot_worker = None
        self._histogram = None                    # size_histogram.SizeBins
        self._position: list[str] = []
        self._step_line: tuple | None = None    # owner, text, color
        self._height_line: str | None = None    # None: no row for it
        self._status: list[str] = []
        self._mouse_help: list[str] = list(MOUSE_HELP)
        self._click_line: str | None = None       # see set_click_to_move
        self._click_moves = lambda: True
        self._press_on_widget = False             # see the module notes
        self._lost: str | None = None             # the camera's `lost`

        # Zoom about a point: the view pixel that sits at the widget's center.
        self._zoom = 1.0
        self._center: tuple[float, float] | None = None
        self._shown = QRect()                     # where the image lands
        self._pan_from: QPointF | None = None     # middle button held here

        # See "A click is only a click once it is not a double click".
        self._pending_click: tuple[float, float] | None = None
        self._after_double = False                # its release is not a click
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(self._send_click)

        # Remembered per camera label, so a choice made on one feed of the
        # lower camera holds on every other feed of it.
        self._crosshair_choice: dict[str, bool] = {}
        self._marks_choice: dict[str, bool] = {}
        self._marks_available = False
        # "points" for a camera not yet ticked or cleared on this view.
        self.marks_default = False
        # A double click fits the picture. Off on a page where it is a
        # command of its own (Manual control's move); the wheel still does.
        self.double_click_fits = True
        # A middle drag pans a zoomed picture. Off where only the wheel is
        # to work (slice picking).
        self.pan_enabled = True
        self._stats_enabled = False               # see enable_stats_button
        self._corner: list[QWidget] = []          # see add_corner_widget
        self._top: list[QWidget] = []             # see add_top_widget
        self._top_row: list[QWidget] = []         # see add_top_row_widget
        self._page_chips: list[QPushButton] = []  # see add_chip
        self._top_left: QWidget | None = None     # see add_top_left_widget
        self._build_controls()

        self._timer = QTimer(self)
        self._timer.setInterval(max(1, 1000 // REFRESH_HZ))
        self._timer.timeout.connect(self._tick)
        # Started by showEvent, never here: a page built but never shown gets
        # no hideEvent either, so a timer started here read and rescaled
        # every frame for nobody, beside the view on screen (#36).

    def _build_controls(self) -> None:
        """The two controls that sit on the picture. Children of the widget,
        laid out by hand in resizeEvent: the picture underneath is drawn by
        paintEvent and has no layout to join."""
        self.crosshair_box = self._chip("Crosshair")
        self.crosshair_box.setChecked(True)
        self.crosshair_box.toggled.connect(self._crosshair_toggled)

        self.marks_box = self._chip("Points")
        self.marks_box.setToolTip("Show saved positions and memo points.")
        self.marks_box.toggled.connect(self._marks_toggled)
        self.marks_box.hide()

        self.sizes_box = self._chip("Sizes")
        self.sizes_box.setChecked(True)
        self.sizes_box.setToolTip("Show the size histogram.")
        self.sizes_box.toggled.connect(lambda _on: (self._place_controls(),
                                                    self.update()))
        self.sizes_box.hide()

        # Saving the picture: an icon on the picture, as the toggles are.
        import qtawesome as qta
        self.snapshot_button = QToolButton(self)
        self.snapshot_button.setIcon(qta.icon("mdi6.camera", color="white"))
        self.snapshot_button.setToolTip(
            "Save the raw frame to the Images folder.")
        self.snapshot_button.setAccessibleName("Save the picture")
        self.snapshot_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.snapshot_button.setStyleSheet(overlay_button("QToolButton", 0))
        self.snapshot_button.setFixedSize(SIZES["overlay-button"],
                                          SIZES["overlay-button"])
        self.snapshot_button.clicked.connect(self.save_snapshot)
        self.snapshot_button.hide()

        # In the size histogram's corner: the page's statistics window.
        self.stats_button = QToolButton(self)
        self.stats_button.setIcon(qta.icon("mdi6.chart-box-outline",
                                           color="white"))
        self.stats_button.setToolTip("Cuboid statistics")
        self.stats_button.setCheckable(True)
        self.stats_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stats_button.setStyleSheet(overlay_button("QToolButton", 0))
        self.stats_button.setFixedSize(SIZES["overlay-button"],
                                       SIZES["overlay-button"])
        self.stats_button.toggled.connect(self.stats_toggled)
        self.stats_button.hide()

        # Both appear with a camera; without one there is only the placeholder.
        self.crosshair_box.hide()
        self._place_controls()

    def _chip(self, text: str) -> QPushButton:
        """A layer's toggle on the picture. No keyboard focus: the keys over
        a feed belong to the jog panel."""
        chip = QPushButton(text, self)
        chip.setCheckable(True)
        chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        chip.setStyleSheet(overlay_button())
        return chip

    # -- what it is showing --------------------------------------------------

    @property
    def camera(self):
        return self._camera

    def set_camera(self, camera) -> None:
        """Attach or detach. Passing None leaves the placeholder up."""
        if camera is self._camera:
            return
        self._camera = camera
        self._raw = None
        self._image = None
        self._lost = None
        self._zoom = 1.0
        self._center = None
        self._sync_controls()
        self.update()
        self.camera_changed.emit()

    # -- the controls on the picture -----------------------------------------

    def _label(self) -> str:
        return str(getattr(self._camera, "label", "") or "")

    def _sync_controls(self) -> None:
        """The crosshair from memory or from the label; the boxes shown
        for a camera."""
        label = self._label()
        wanted = self._crosshair_choice.get(
            label, UNDER_WORD not in label.lower())
        self.crosshair_box.blockSignals(True)
        self.crosshair_box.setChecked(wanted)
        self.crosshair_box.blockSignals(False)
        self.crosshair_box.setVisible(self._camera is not None)
        self.snapshot_button.setVisible(self._camera is not None)
        self.marks_box.blockSignals(True)
        self.marks_box.setChecked(self._marks_choice.get(label,
                                                         self.marks_default))
        self.marks_box.blockSignals(False)
        self.marks_box.setVisible(self._camera is not None
                                  and self._marks_available)
        self.sizes_box.setVisible(self._camera is not None
                                  and self._histogram is not None)
        for chip in self._page_chips:
            chip.setVisible(self._camera is not None)

        self._place_controls()

    @property
    def crosshair(self) -> bool:
        return self.crosshair_box.isChecked()

    @crosshair.setter
    def crosshair(self, on: bool) -> None:
        self.crosshair_box.setChecked(bool(on))

    def _crosshair_toggled(self, on: bool) -> None:
        if self._camera is not None:
            self._crosshair_choice[self._label()] = bool(on)
        self.update()

    @property
    def marks_shown(self) -> bool:
        return self.marks_box.isVisible() and self.marks_box.isChecked()

    def set_marks_available(self, available: bool) -> None:
        """Whether there are marks to offer, which is what shows the box."""
        available = bool(available)
        if available == self._marks_available:
            return
        self._marks_available = available
        self.marks_box.setVisible(self._camera is not None and available)
        self._place_controls()
        self.update()

    def set_marks(self, primitives) -> None:
        """The marks layer, in sensor coordinates like `set_overlay_items`;
        drawn while the Points chip is on."""
        self._marks = list(primitives or ())
        self.update()

    # -- saving the picture -------------------------------------------------

    def save_snapshot(self) -> None:
        """The frame on screen, whole and without overlays, to a PNG in the
        Images folder. On a worker; `snapshot_saved` says where."""
        frame = self._raw
        if frame is None or (self._snapshot_worker is not None
                             and self._snapshot_worker.running):
            return
        label = "".join(c if c.isalnum() or c in "-_" else "_"
                        for c in (self._label() or "camera"))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = paths.images_dir() / f"{label}_{stamp}.png"
        frame = frame.copy()                  # the grab loop moves on

        def write():
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"could not write {path}")
            return str(path)

        from ..workers import Worker
        worker = Worker(write, what="saving the picture")
        self._snapshot_worker = worker
        worker.finished.connect(self._snapshot_done)
        worker.failed.connect(self._snapshot_failed)
        self.snapshot_button.setEnabled(False)
        worker.start()

    def _snapshot_done(self, path: str) -> None:
        self._snapshot_worker = None
        self.snapshot_button.setEnabled(True)
        show_toast(self, f"Saved: {Path(path).name}")
        self.snapshot_saved.emit(path)

    def _snapshot_failed(self, reason: str) -> None:
        self._snapshot_worker = None
        self.snapshot_button.setEnabled(True)
        show_toast(self, f"Not saved: {reason.splitlines()[0]}", refusal=True)

    def set_histogram(self, bins) -> None:
        """The size histogram to draw over the picture, or None. See the
        module docstring."""
        self._histogram = bins
        self.sizes_box.setVisible(self._camera is not None and bins is not None)
        self._place_controls()
        self.update()

    def enable_stats_button(self, on: bool = True) -> None:
        """The chart button in the size histogram's corner; see the module
        docstring."""
        self._stats_enabled = bool(on)
        self._place_controls()

    def set_stats_open(self, shown: bool) -> None:
        """The button's state, for a window closed by its own title bar."""
        self.stats_button.blockSignals(True)
        self.stats_button.setChecked(bool(shown))
        self.stats_button.blockSignals(False)

    def _hist_rect(self) -> QRect | None:
        """Where the size histogram is drawn, or None when it is not."""
        if self._histogram is None or not self.sizes_box.isChecked() \
                or self._camera is None:
            return None
        width, height = HIST_BOX
        if self.width() < 2 * width or self.height() < 2 * height:
            return None                           # no room on a small view
        mouse = self._mouse_rect()
        bottom = mouse.top() - 4 if mouse is not None else self.height() - 8
        return QRect(8, bottom - height, width, height)

    def add_corner_widget(self, widget: QWidget) -> None:
        """Float `widget` over the picture's bottom-right corner, at its own
        size: a page's jog pad (`JogPanel.show_position_on`). Shown and
        hidden by its owner; two pages' pads on one view take turns."""
        widget.setParent(self)
        widget.installEventFilter(self)
        self._corner.append(widget)
        self._place_controls()

    def add_top_widget(self, widget: QWidget) -> None:
        """Float `widget` along the picture's top edge, right-aligned left of
        the chips, in the overlay's style: a page's button over the picture
        (Picking's Camera to dish center)."""
        widget.setParent(self)
        widget.setStyleSheet(overlay_button())
        widget.installEventFilter(self)
        self._top.append(widget)
        self._place_controls()

    def add_top_row_widget(self, widget: QWidget) -> None:
        """Float `widget` in a row of its own over the chips, right-aligned,
        the page's lines going under the chips: Manual pick Run's Look at and
        Detect cuboids. Other pages keep one row (`add_top_widget`)."""
        widget.setParent(self)
        widget.setStyleSheet(overlay_button(height=SIZES["overlay-action"]))
        widget.setFixedHeight(SIZES["overlay-action"])
        widget.installEventFilter(self)
        self._top_row.append(widget)
        self._place_controls()

    def add_chip(self, text: str) -> QPushButton:
        """A layer's toggle of the page's own, after Points, off and shown
        with a camera as the others are: Manual pick Run's Past picks."""
        chip = self._chip(text)
        chip.setVisible(self._camera is not None)
        self._page_chips.append(chip)
        self._place_controls()
        return chip

    def add_top_left_widget(self, widget: QWidget) -> None:
        """Float `widget` at the top of the status plate, which is drawn
        behind it, X, Y and Z under it: Manual Work's TipGauge. One per
        view."""
        widget.setParent(self)
        widget.installEventFilter(self)
        self._top_left = widget
        self._place_controls()

    def eventFilter(self, watched, event) -> bool:
        """A corner or top widget that changed its size or was shown is
        placed again."""
        if (watched in self._corner or watched in self._top
                or watched in self._top_row or watched is self._top_left) \
                and event.type() in (QEvent.Type.LayoutRequest,
                                     QEvent.Type.Show):
            self._place_controls()
        return False

    def _marks_toggled(self, on: bool) -> None:
        if self._camera is not None:
            self._marks_choice[self._label()] = bool(on)
        self.marks_toggled.emit(bool(on))
        self.update()

    def _place_controls(self) -> None:
        margin = 8
        top = margin
        if any(not widget.isHidden() for widget in self._top_row):
            self._place_row(reversed(self._top_row), top)
            top += SIZES["overlay-action"] + margin
        # One row along the top edge, from the right: the picture button,
        # the chips, the page's buttons.
        self._place_row((self.snapshot_button, self.sizes_box,
                         *reversed(self._page_chips), self.marks_box,
                         self.crosshair_box, *reversed(self._top)), top)
        if self._top_left is not None:
            size = self._top_left.sizeHint()
            self._top_left.setGeometry(margin, margin, size.width(),
                                       size.height())
        for widget in self._corner:
            size = widget.sizeHint()
            widget.setGeometry(self.width() - size.width() - margin,
                               self.height() - size.height() - margin,
                               size.width(), size.height())
        # The chart button in the histogram's top-right corner.
        hist = self._hist_rect() if self._stats_enabled else None
        if hist is None:
            self.stats_button.hide()
        else:
            self.stats_button.move(hist.right() - self.stats_button.width() - 3,
                                   hist.top() + 3)
            self.stats_button.show()
            self.stats_button.raise_()

    def _place_row(self, widgets, top: int) -> None:
        """`widgets` from the right edge leftward; the hidden ones take no
        room."""
        margin = 8
        right = self.width() - margin
        for widget in widgets:
            if widget.isHidden():
                continue
            size = widget.sizeHint().expandedTo(widget.minimumSize()) \
                .boundedTo(widget.maximumSize())
            right -= size.width()
            widget.setGeometry(right, top, size.width(), size.height())
            right -= margin // 2

    # -- zoom ----------------------------------------------------------------

    @property
    def zoom(self) -> float:
        return self._zoom

    def wheelEvent(self, event) -> None:
        if self._image is None:
            return
        notches = event.angleDelta().y() / 120.0
        if not notches:
            return
        factor = ZOOM_STEP ** notches
        new = max(ZOOM_MIN, min(ZOOM_MAX, self._zoom * factor))
        if new == self._zoom:
            return
        # Keep the view pixel under the cursor where it is.
        cursor = event.position()
        scale_old = self._box.width() / max(1, self._view_size[0])
        px = (cursor.x() - self._box.x()) / scale_old
        py = (cursor.y() - self._box.y()) / scale_old
        scale_new = scale_old * new / self._zoom
        self._zoom = new
        if new == ZOOM_MIN:
            self._center = None
        else:
            # The view pixel at the widget center, with the cursor pinned.
            center = self.rect().center()
            self._center = (px + (center.x() - cursor.x()) / scale_new,
                            py + (center.y() - cursor.y()) / scale_new)
        self._dirty = True
        self._rebuild()
        self.update()
        event.accept()

    def _over_widget(self, position: QPointF) -> bool:
        """Whether a widget floats at this point over the picture, or
        chrome was painted there: a press there is never a click on the
        picture."""
        point = position.toPoint()
        return (self.childAt(point) is not None
                or any(box.contains(point) for box in self._chrome))

    def mousePressEvent(self, event) -> None:
        self._press_on_widget = self._over_widget(event.position())
        if self._press_on_widget:
            event.accept()
            return
        if (event.button() == Qt.MouseButton.MiddleButton
                and self.pan_enabled
                and self._image is not None and self._zoom != ZOOM_MIN):
            self._pan_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan_from is None:
            super().mouseMoveEvent(event)
            return
        position = event.position()
        delta = position - self._pan_from
        self._pan_from = position
        scale = self._box.width() / max(1, self._view_size[0])
        if self._center is not None and scale > 0:
            # The picture follows the hand, so the center moves against it.
            self._center = (self._center[0] - delta.x() / scale,
                            self._center[1] - delta.y() / scale)
            self._dirty = True
            self._rebuild()
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_from is not None:
            self._pan_from = None
            self.unsetCursor()
            event.accept()
            return
        if self._press_on_widget or self._over_widget(event.position()):
            self._press_on_widget = False
            self._after_double = False
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            point = self._sensor_point(event.position())
            if point is not None:
                self.right_clicked.emit(*point)
        if event.button() == Qt.MouseButton.LeftButton and self._after_double:
            self._after_double = False
        elif event.button() == Qt.MouseButton.LeftButton and self._image is not None:
            position = event.position()
            if self._shown.contains(position.toPoint()):
                inverse, ok = self._transform.inverted()
                if ok:
                    point = inverse.map(position)
                    self._pending_click = (point.x(), point.y())
                    self._click_timer.start(
                        QApplication.doubleClickInterval())
        super().mouseReleaseEvent(event)

    def _sensor_point(self, position: QPointF) -> tuple[float, float] | None:
        """The sensor pixel under a widget position on the picture, or
        None off it."""
        if self._image is None or not self._shown.contains(position.toPoint()):
            return None
        inverse, ok = self._transform.inverted()
        if not ok:
            return None
        point = inverse.map(position)
        return point.x(), point.y()

    def _send_click(self) -> None:
        click, self._pending_click = self._pending_click, None
        if click is not None and self._click_moves():
            self.clicked.emit(*click)

    def mouseDoubleClickEvent(self, event) -> None:
        # The first click of the pair is not a click; see the module notes.
        self._click_timer.stop()
        self._pending_click = None
        self._after_double = True
        if self._over_widget(event.position()):
            self._press_on_widget = True
            event.accept()
            return
        if (event.button() == Qt.MouseButton.LeftButton
                and self._image is not None
                and self._shown.contains(event.position().toPoint())):
            inverse, ok = self._transform.inverted()
            if ok:
                point = inverse.map(event.position())
                self.double_clicked.emit(point.x(), point.y())
        if self.double_click_fits and self._zoom != ZOOM_MIN:
            self._zoom = ZOOM_MIN
            self._center = None
            self._dirty = True
            self._rebuild()
            self.update()
        super().mouseDoubleClickEvent(event)

    @property
    def live(self) -> bool:
        return self._live

    @live.setter
    def live(self, value: bool) -> None:
        self._live = bool(value)

    @property
    def held_frame(self) -> np.ndarray | None:
        """The frame currently on screen, in sensor pixels. Not a copy."""
        return self._raw

    def hold(self, frame: np.ndarray | None) -> None:
        """Show this frame and stop reading the camera.

        One call rather than two, because `live = False` followed by assigning a
        frame leaves a window in which the old picture is up and the new tables
        are being drawn on it.
        """
        self._live = False
        self._raw = frame
        self._dirty = True
        self._rebuild()
        self.update()

    def resume(self) -> None:
        self._live = True

    def set_overlay_items(self, primitives) -> None:
        """Draw these over the picture, in **sensor** coordinates.

        They come from `viz.overlays.items`, which is also what the cv2
        renderer takes, so the same list drawn either way lands in the same
        place. Nothing is drawn into the frame: at 4000x3000 that is 36 MB of
        copy per repaint, and the overlay would then be resampled along with
        the picture instead of staying a crisp line over it.
        """
        self._overlay = list(primitives or ())
        self._overlay_layer = None
        self.update()

    def set_position(self, lines) -> None:
        """Where the gantry is, in the status plate. Empty removes it.

        On the picture rather than in a panel beside it: the operator jogging
        is looking here, and a readout at the other side of the window is one
        they have to look away to check. `JogPanel.position_changed` is what
        normally feeds it.
        """
        self._position = [str(line) for line in lines or ()]
        self.update()

    def set_step_line(self, owner, text: str = "", color: str = "") -> None:
        """The jog pad's step, the status plate's last line: `text` in
        `color`. It says, it is no control. No text takes `owner`'s line
        away and leaves another's: two pads on one view take turns, and
        either may hide first."""
        if text:
            self._step_line = (owner, text, color)
        elif self._step_line is not None and self._step_line[0] is owner:
            self._step_line = None
        self.update()

    @property
    def step_line(self) -> tuple[str, str] | None:
        """The line shown, (text, color), or None."""
        return None if self._step_line is None else self._step_line[1:]

    def set_height_line(self, text: str | None) -> None:
        """The one line under the status plate: the heights of the slot
        under Manual pick Run's crosshair (#95), and never a message. ""
        keeps its row, empty, so what is under it stays put as the line
        comes and goes; None, as it starts, has no row: no other page has
        one."""
        self._height_line = None if text is None else str(text)
        self.update()

    @property
    def height_line(self) -> str:
        """The line under X, Y and Z, "" with none."""
        return self._height_line or ""

    def set_mouse_help(self, lines) -> None:
        """What the mouse does on this picture, one row in the bottom-left
        corner: "gesture   what it does" per item. Empty removes it."""
        self._mouse_help = [str(line) for line in lines or ()]
        self._place_controls()
        self.update()

    def set_click_to_move(self, line: str, available) -> None:
        """A left click on this picture moves the robot: `line` ("gesture
        what it does") leads the mouse row while `available()` - the
        profile has a pixel map - and a click is sent only then; until it
        is, the row says to use the arrows. Asked at each paint and click,
        so a calibration saved meanwhile is seen at once."""
        self._click_line = str(line)
        self._click_moves = available
        self._place_controls()
        self.update()

    @property
    def mouse_help(self) -> list[str]:
        """The mouse row as shown: the click-to-move line, or what to do
        instead, then the page's own items."""
        if self._click_line is None:
            return list(self._mouse_help)
        first = self._click_line if self._click_moves() else NO_CLICK_MOVE
        return [first, *self._mouse_help]

    def set_status(self, lines) -> None:
        """Lines of text along the top edge, left of the page's buttons:
        what the page shows as long as it holds - found counts, the marker
        seen. Never a message (that is a toast), and never under the
        position. Chrome like the position, so it is drawn in widget pixels
        and reads the same at any frame size or zoom rather than being
        scaled along with the picture. Empty removes it."""
        self._status = [str(line) for line in lines or ()]
        self.update()

    @property
    def aspect(self) -> float:
        """Width over height of what is shown; the upper camera's 4:3
        until there is a frame to measure."""
        width, height = self._view_size
        return width / height if width > 0 and height > 0 else DEFAULT_ASPECT

    @property
    def transform(self) -> QTransform:
        """Sensor pixels to widget pixels. Identity while nothing is shown."""
        return QTransform(self._transform)

    def sensor_to_widget(self, x: float, y: float) -> QPointF:
        return self._transform.map(QPointF(float(x), float(y)))

    # -- the pull loop -------------------------------------------------------

    def _tick(self) -> None:
        camera = self._camera
        if camera is None:
            return
        # Looked at even while a frame is held: a run's picture stays put,
        # but whether the camera behind it is there is news either way.
        lost = getattr(camera, "lost", None)
        if lost != self._lost:
            self._lost = lost
            self.update()
        if not self._live:
            return
        ok, frame = camera.read()
        if not ok or frame is None:
            return

        if frame is self._raw and not self._dirty:
            # The camera has not produced anything new. Rebuilding would
            # resample the same pixels; repainting would draw them again.
            return
        self._raw = frame
        self._rebuild()
        self.update()
        self.frame_shown.emit()

    # -- scaling, exactly once per frame -------------------------------------

    def _view_of(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        """The part worth looking at, and where it starts on the sensor.

        Origin and crop come from one call. They were two once, and disagreed:
        `center_crop_box` answers with the centered square whatever it is asked,
        so at a crop of 1.0 it still returns a non-zero origin, and every box
        drawn was shifted by it — DESIGN section 5.
        """
        crop = float(getattr(self._camera, "crop", 1.0)) if self._camera else 1.0
        if crop == 1.0:
            return frame, 0, 0
        x0, y0, side = center_crop_box(frame.shape, crop)
        return frame[y0:y0 + side, x0:x0 + side], x0, y0

    def _rebuild(self) -> None:
        """Build the QImage and the transform. Never called from paintEvent."""
        self._dirty = False
        frame = self._raw
        if frame is None:
            self._image = None
            self._box = QRect()
            self._view_size = (0, 0)
            self._transform = QTransform()
            return

        view, x0, y0 = self._view_of(frame)
        height, width = view.shape[:2]
        box = self._fit(width, height)
        if (width, height) != self._view_size:
            self._view_size = (width, height)
            self.aspect_changed.emit()

        if self._zoom != ZOOM_MIN:
            box = self._zoomed(box, width, height)
        self._box = box
        scale = box.width() / width

        # Only what is on screen is resampled. At zoom 1 that is the whole
        # frame to the box; zoomed in it is the visible part of the frame to
        # the widget, which costs the same whatever the zoom.
        shown_rect = box.intersected(self.rect())
        if shown_rect.isEmpty():
            shown_rect = box
        sx0 = int((shown_rect.x() - box.x()) / scale)
        sy0 = int((shown_rect.y() - box.y()) / scale)
        sx1 = min(width, int(np.ceil((shown_rect.right() + 1 - box.x()) / scale)))
        sy1 = min(height, int(np.ceil((shown_rect.bottom() + 1 - box.y()) / scale)))
        part = view[sy0:sy1, sx0:sx1]
        # The rect the cut-out lands on, in whole widget pixels, so that the
        # image's edge and the cut-out's edge are the same pixel.
        target = QRect(int(round(box.x() + sx0 * scale)),
                       int(round(box.y() + sy0 * scale)),
                       max(1, int(round((sx1 - sx0) * scale))),
                       max(1, int(round((sy1 - sy0) * scale))))
        self._shown = target

        pw = part.shape[1]
        if pw > RESIZE_ABOVE * max(1, target.width()):
            # INTER_AREA is the correct filter for a large reduction, and it
            # also lands the array contiguous, which to_qimage requires.
            shown = cv2.resize(part, (target.width(), target.height()),
                               interpolation=cv2.INTER_AREA)
        elif self._zoom != ZOOM_MIN and pw < target.width():
            # Enlarging: linear, so pixels read as pixels rather than as
            # blur, and it lands contiguous like the reduction does.
            shown = cv2.resize(part, (target.width(), target.height()),
                               interpolation=cv2.INTER_LINEAR)
        else:
            # A crop is a slice and so is not contiguous. This is the one path
            # where the copy is real, and it is a small frame by construction.
            shown = part if part.flags["C_CONTIGUOUS"] else np.ascontiguousarray(part)

        self._image = to_qimage(shown)
        self._transform = (QTransform()
                           .translate(box.x(), box.y())
                           .scale(scale, scale)
                           .translate(-x0, -y0))

    def _zoomed(self, base: QRect, width: int, height: int) -> QRect:
        """The fitted box enlarged by the zoom and placed so that `_center`
        sits at the widget's center, then clamped so no edge of the frame
        leaves a gap while the frame is larger than the widget."""
        scale = base.width() / width * self._zoom
        w, h = width * scale, height * scale
        if self._center is None:
            self._center = (width / 2.0, height / 2.0)
        cx, cy = self._center
        center = self.rect().center()
        x = center.x() - cx * scale
        y = center.y() - cy * scale
        avail = self.rect()
        if w >= avail.width():
            x = min(avail.x(), max(avail.x() + avail.width() - w, x))
        else:
            x = avail.x() + (avail.width() - w) / 2
        if h >= avail.height():
            y = min(avail.y(), max(avail.y() + avail.height() - h, y))
        else:
            y = avail.y() + (avail.height() - h) / 2
        # Write the clamp back, so the next wheel starts from where we are.
        self._center = ((center.x() - x) / scale, (center.y() - y) / scale)
        return QRectF(x, y, w, h).toRect()

    def _fit(self, width: int, height: int) -> QRect:
        """The largest rectangle of the frame's aspect that fits, centered."""
        if width <= 0 or height <= 0:
            return QRect(0, 0, 0, 0)
        available = self.rect()
        scale = min(available.width() / width, available.height() / height)
        shown_w = max(1, int(width * scale))
        shown_h = max(1, int(height * scale))
        return QRect(available.x() + (available.width() - shown_w) // 2,
                     available.y() + (available.height() - shown_h) // 2,
                     shown_w, shown_h)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # The cached scale is only right for one widget size.
        self._rebuild()
        self._place_controls()

    # -- only while it is on screen ------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:
        """A page the operator is not looking at costs nothing.

        The pages live in a QStackedWidget, so switching away hides this
        without destroying it, and a timer left running would keep reducing a
        36 MB frame thirty times a second for nobody. The camera itself is
        untouched: it belongs to the session and its grab thread carries on.
        """
        self._timer.stop()
        super().hideEvent(event)

    # -- drawing -------------------------------------------------------------

    def _overlay_pixmap(self) -> QPixmap:
        """The overlay drawn once into a transparent layer the widget's size,
        and drawn again only when the items, the transform or the size change.

        A live feed repaints at its frame rate and a picking run's view every
        100 ms, and a full dish is some 650 contours: painted afresh each time
        they took the GUI thread most of its time, and the GIL with it, which
        slowed the run's own analysis by the number of cuboids in the dish.
        """
        dpr = self.devicePixelRatioF()
        key = (QTransform(self._transform), self.size(), dpr)
        cached = self._overlay_layer
        if cached is not None and cached[:3] == key:
            return cached[3]
        pixmap = QPixmap(self.size() * dpr)
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        layer = QPainter(pixmap)
        overlay_painter.paint(layer, self._overlay, self._transform)
        layer.end()
        self._overlay_layer = (*key, pixmap)
        return pixmap

    def paintEvent(self, event) -> None:
        """Draws, and computes nothing. Everything it needs was built when the
        frame arrived or when the widget was resized."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), BACKDROP)
        self._chrome = []

        if self._image is None:
            self._draw_placeholder(painter)
            # Where the gantry is does not depend on there being a picture.
            self._draw_plate(painter)
            self._draw_status(painter)
            painter.end()
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(self._shown, self._image)
        if self._overlay:
            painter.drawPixmap(0, 0, self._overlay_pixmap())
        if self._marks and self.marks_shown:
            overlay_painter.paint(painter, self._marks, self._transform)
        if self.crosshair_box.isChecked():
            self._draw_crosshair(painter, self._box)
        if self._histogram is not None and self.sizes_box.isChecked():
            self._draw_histogram(painter)
        self._draw_plate(painter)
        self._draw_status(painter)
        self._draw_mouse_help(painter)
        painter.end()

    def _draw_placeholder(self, painter: QPainter) -> None:
        painter.setPen(QPen(QColor(120, 120, 128)))
        painter.setFont(ui_font(14))
        text = ("no camera" if self._camera is None else
                "waiting for the first frame")
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)

    def _draw_crosshair(self, painter: QPainter, box: QRect) -> None:
        painter.setPen(QPen(CROSSHAIR, CROSSHAIR_WIDTH))
        cx, cy = box.center().x(), box.center().y()
        painter.drawLine(cx - CROSSHAIR_ARM, cy, cx + CROSSHAIR_ARM, cy)
        painter.drawLine(cx, cy - CROSSHAIR_ARM, cx, cy + CROSSHAIR_ARM)

    def _draw_histogram(self, painter: QPainter) -> None:
        """The size histogram, small, in the bottom-left corner: clear of
        the jog pad on the right, over the mouse row.
        The same bins as the page's plot, so the two count alike."""
        bins = self._histogram
        box = self._hist_rect()
        if box is None:
            return
        width, height = box.width(), box.height()
        self._fill(painter, box, SIZES["radius-card"])
        painter.setFont(ui_font(11, 500))
        metrics = painter.fontMetrics()
        line = metrics.height()
        pad = CAPTION_PAD
        # The plot area: under a line for the largest count, over a line for
        # the window's edges and a line for the sentence.
        plot = QRect(box.x() + pad, box.y() + pad + line, width - 2 * pad,
                     height - 2 * pad - 3 * line)
        x0, x1 = bins.x_range
        scale = plot.width() / (x1 - x0)

        def x_of(value: float) -> float:
            return plot.left() + (value - x0) * scale

        band = QRectF(x_of(bins.low), plot.top(),
                      x_of(bins.high) - x_of(bins.low), plot.height())
        painter.fillRect(band, QColor(*WINDOW_EDGE, 45))
        painter.setPen(QPen(QColor(*WINDOW_EDGE), 1.5))
        for edge in (bins.low, bins.high):
            painter.drawLine(QPointF(x_of(edge), plot.top()),
                             QPointF(x_of(edge), plot.bottom()))
        peak = max(1, int(bins.counts.max()))
        bar_width = max(1.0, bins.width * scale * 0.92)
        painter.setPen(Qt.PenStyle.NoPen)
        for center, count, inside in zip(bins.centers, bins.counts,
                                         bins.inside_bins):
            if not count:
                continue
            bar_height = plot.height() * count / peak
            colour = (QColor(*INSIDE, INSIDE_ALPHA) if inside
                      else QColor(*OUTSIDE, OUTSIDE_ALPHA))
            painter.fillRect(QRectF(x_of(center) - bar_width / 2,
                                    plot.bottom() - bar_height,
                                    bar_width, bar_height), colour)
        painter.setPen(QPen(CAPTION_FG))
        painter.drawText(QRect(plot.left(), box.y() + pad, plot.width(), line),
                         Qt.AlignmentFlag.AlignLeft, f"sizes, µm  ·  max {peak}")
        for edge in (bins.low, bins.high):
            text = f"{edge:g}"
            half = metrics.horizontalAdvance(text) / 2
            painter.drawText(QPointF(x_of(edge) - half,
                                     plot.bottom() + line), text)
        painter.drawText(QRect(plot.left(), plot.bottom() + line + 2,
                               plot.width(), line),
                         Qt.AlignmentFlag.AlignLeft,
                         f"{bins.inside} of {bins.total} inside  ·  "
                         f"{bins.smaller} smaller, {bins.bigger} bigger")

    def _lost_lines(self) -> list[str]:
        """At the top while the camera is being opened again: the
        picture above is its last frame, not a live one."""
        if not self._lost:
            return []
        return [self._lost, "the picture is the last frame before it"]

    def _fill(self, painter: QPainter, box: QRect,
              radius: int = SIZES["overlay-radius"]) -> None:
        """The overlay's fill and border, and a press there is no click."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(CAPTION_BORDER, 1))
        painter.setBrush(CAPTION_BG)
        painter.drawRoundedRect(QRectF(box).adjusted(0.5, 0.5, -0.5, -0.5),
                                radius, radius)
        painter.restore()
        self._chrome.append(box)

    def _draw_plate(self, painter: QPainter) -> None:
        """The status plate, the top-left corner: the page's widget, X, Y
        and Z one per line, the step, a line apart; under it the height
        line and what says the picture is an old one. As wide as the widest
        step, so that a change of number moves nothing."""
        font = mono_font(13, 500)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        line = metrics.height()
        widget = self._top_left if (self._top_left is not None
                                    and not self._top_left.isHidden()) else None
        axes = [part for text in self._position for part in text.split("  ")]
        groups = len(axes) > 0, self._step_line is not None
        top = PLATE_MARGIN
        if widget is not None or any(groups):
            width = 2 * PLATE_PAD + max(metrics.horizontalAdvance(text)
                                        for text in (WIDEST_STEP, *axes))
            if widget is not None:
                width = max(width, widget.width())
            height = (widget.height() if widget is not None else 0)
            height += (len(axes) * line + 2 * CAPTION_PAD) if axes else 0
            height += (line + 2 * CAPTION_PAD) if groups[1] else 0
            box = QRect(PLATE_MARGIN, top, width, height)
            self._fill(painter, box, SIZES["radius-card"])
            y = box.top()
            if widget is not None:
                y += widget.height()
            flags = (Qt.AlignmentFlag.AlignLeft
                     | Qt.AlignmentFlag.AlignVCenter)
            if axes:
                if y > box.top():
                    self._draw_divider(painter, box, y)
                y += CAPTION_PAD
                painter.setPen(QPen(CAPTION_FG))
                for text in axes:
                    painter.drawText(QRect(box.left() + PLATE_PAD, y,
                                           width - 2 * PLATE_PAD, line),
                                     flags, text)
                    y += line
                y += CAPTION_PAD
            if groups[1]:
                if y > box.top():
                    self._draw_divider(painter, box, y)
                _owner, text, color = self._step_line
                painter.setPen(QPen(QColor(color)))
                painter.drawText(QRect(box.left() + PLATE_PAD, y + CAPTION_PAD,
                                       width - 2 * PLATE_PAD, line),
                                 flags, text)
            top = box.bottom() + 1 + CAPTION_GAP
        painter.setFont(ui_font(13, 600))
        if self._height_line is not None:
            painter.setPen(QPen(CAPTION_FG))
            top = CAPTION_GAP + (
                self._draw_box(painter, top, [self._height_line])
                if self._height_line else
                top + painter.fontMetrics().height() + 2 * CAPTION_PAD)
        if self._lost_lines():
            painter.setPen(QPen(CAPTION_FG))
            self._draw_box(painter, top, self._lost_lines())

    def _draw_divider(self, painter: QPainter, box: QRect, y: int) -> None:
        painter.setPen(QPen(CAPTION_BORDER, 1))
        painter.drawLine(box.left() + 1, y, box.right() - 1, y)

    def _draw_status(self, painter: QPainter) -> None:
        """The page's lines (`set_status`) on the top edge, ending where
        its buttons begin; under the chips on a page with a row of its own."""
        if not self._status:
            return
        painter.setFont(ui_font(13, 600))
        painter.setPen(QPen(CAPTION_FG))
        metrics = painter.fontMetrics()
        width = 2 * CAPTION_PAD + max(metrics.horizontalAdvance(line)
                                      for line in self._status)
        row = [widget for widget in (self.snapshot_button, self.sizes_box,
                                     *self._page_chips, self.marks_box,
                                     self.crosshair_box, *self._top)
               if not widget.isHidden()]
        if self._top_row:
            bottoms = [widget.geometry().bottom() for widget in
                       (*self._top_row, *row) if not widget.isHidden()]
            top = max(bottoms, default=PLATE_MARGIN) + 1 + PLATE_MARGIN
            self._draw_box(painter, top, self._status,
                           left=self.width() - PLATE_MARGIN - width)
            return
        right = min([self.width() - PLATE_MARGIN]
                    + [widget.x() for widget in row])
        self._draw_box(painter, PLATE_MARGIN, self._status,
                       left=right - CAPTION_GAP - width)

    def _mouse_rect(self) -> QRect | None:
        """Where the mouse row goes: the bottom-left corner, or None when
        there is nothing to say."""
        if not self.mouse_help:
            return None
        height = QFontMetrics(ui_font(13)).height() + 8
        return QRect(8, self.height() - 8 - height, self.width() - 16,
                     height)

    def _draw_mouse_help(self, painter: QPainter) -> None:
        """One quiet row, "Wheel zoom   Middle-drag pan", on a translucent
        strip as the other boxes: the gesture in the boxes' ink, what it
        does dimmer. Cut at the jog pad, if one is over the corner beside
        it."""
        row = self._mouse_rect()
        if row is None:
            return
        right = min([w.geometry().left() for w in self._corner
                     if w.isVisible()] + [row.right()]) - 8
        font, bold = ui_font(13), ui_font(13, 600)
        items = []                       # [(text, font, ink)] per item
        x = row.left() + CAPTION_PAD
        for line in self.mouse_help:
            gesture, sep, what = line.partition(MOUSE_SPLIT)
            pieces = [(gesture.strip(), bold, CAPTION_FG)]
            if sep:
                pieces.append((" " + what.strip(), font, MOUSE_WHAT))
            width = sum(QFontMetrics(f).horizontalAdvance(t)
                        for t, f, _ in pieces)
            if x + width > right:
                break
            items.append(pieces)
            x += width + MOUSE_GAP
        if not items:
            return
        self._fill(painter, QRect(row.left(), row.top(),
                                  x - MOUSE_GAP + CAPTION_PAD - row.left(),
                                  row.height()))
        x = row.left() + CAPTION_PAD
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        for pieces in items:
            for text, face, ink in pieces:
                painter.setFont(face)
                painter.setPen(QPen(ink))
                advance = painter.fontMetrics().horizontalAdvance(text)
                painter.drawText(QRect(x, row.top(), advance + 1,
                                       row.height()), flags, text)
                x += advance
            x += MOUSE_GAP

    def _draw_box(self, painter: QPainter, top: int, lines: list[str],
                  left: int = 8) -> int:
        """One box of left-aligned lines, in the overlay's style; returns
        its bottom."""
        metrics = painter.fontMetrics()
        pad = CAPTION_PAD
        width = max(metrics.horizontalAdvance(line) for line in lines)
        box = QRect(left, top, width + 2 * pad,
                    metrics.height() * len(lines) + 2 * pad)
        self._fill(painter, box)
        for i, line in enumerate(lines):
            x, y = box.x() + pad, box.y() + pad + i * metrics.height()
            painter.drawText(QRect(x, y, width + 1, metrics.height()),
                             Qt.AlignmentFlag.AlignLeft
                             | Qt.AlignmentFlag.AlignVCenter, line)
        return box.bottom() + 1

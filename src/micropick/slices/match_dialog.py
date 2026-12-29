"""Match the microscope by hand first: a box drawn on the first overview about
where the microscope looks, then the search inside it (the operator,
2026-12-29: "手動粗放，自動細修"). The blurry overview of the bench, focused for
a plate far under the microscope's platform, can match a wrong place when
searched whole; a box puts the search where the operator sees the slice.

The dialog only draws and asks: the window runs the search
(`SliceWindow._run_match`) and hands what it found back with `show_found`.
Accept gives it to the window through `accepted_match`.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..gui.theme.factory import muted_label, primary_button, secondary_button
from .overview import Registration, box_registration

BOX_COLOR = QColor(255, 176, 32)        # amber: the box drawn
FIELD_COLOR = QColor(255, 230, 0)       # yellow: the field found
EARLIER_COLOR = QColor(150, 150, 150)   # gray: the match before


def _pixmap(frame: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class BoxPicture(QWidget):
    """The overview fitted in the widget; a left drag draws the box, in the
    overview's pixels."""

    box_changed = Signal()

    def __init__(self, frame: np.ndarray, parent: QWidget | None = None):
        super().__init__(parent)
        self._pixmap = _pixmap(frame)
        self.image_size = (frame.shape[1], frame.shape[0])
        self.box: tuple[float, float, float, float] | None = None
        self.field: np.ndarray | None = None
        self.earlier: np.ndarray | None = None
        self._from: QPointF | None = None
        self.setMinimumSize(640, 480)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _fit(self) -> tuple[float, float, float]:
        w, h = self.image_size
        k = min(self.width() / w, self.height() / h)
        return k, (self.width() - k * w) / 2, (self.height() - k * h) / 2

    def to_image(self, point: QPointF) -> tuple[float, float]:
        k, ox, oy = self._fit()
        w, h = self.image_size
        x = min(max((point.x() - ox) / k, 0.0), w - 1.0)
        y = min(max((point.y() - oy) / k, 0.0), h - 1.0)
        return x, y

    def _to_widget(self, x: float, y: float) -> QPointF:
        k, ox, oy = self._fit()
        return QPointF(ox + k * x, oy + k * y)

    def set_box(self, box) -> None:
        self.box = None if box is None else tuple(float(v) for v in box)
        self.update()
        self.box_changed.emit()

    def set_field(self, corners) -> None:
        self.field = None if corners is None else np.asarray(corners, float)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._from = event.position()
            x, y = self.to_image(self._from)
            self.set_box((x, y, x, y))
            self.set_field(None)

    def mouseMoveEvent(self, event) -> None:
        if self._from is not None:
            x0, y0 = self.to_image(self._from)
            x1, y1 = self.to_image(event.position())
            self.box = (x0, y0, x1, y1)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._from is not None and \
                event.button() == Qt.MouseButton.LeftButton:
            x0, y0 = self.to_image(self._from)
            x1, y1 = self.to_image(event.position())
            self._from = None
            self.set_box((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))

    def _polygon(self, painter: QPainter, corners, color: QColor,
                 style=Qt.PenStyle.SolidLine) -> None:
        pen = QPen(color, 2, style)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(QPolygonF([self._to_widget(*p) for p in corners]))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        k, ox, oy = self._fit()
        w, h = self.image_size
        painter.drawPixmap(QRectF(ox, oy, k * w, k * h), self._pixmap,
                           QRectF(0, 0, w, h))
        if self.earlier is not None:
            self._polygon(painter, self.earlier, EARLIER_COLOR,
                          Qt.PenStyle.DotLine)
        if self.box is not None:
            x0, y0, x1, y1 = self.box
            self._polygon(painter, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                          BOX_COLOR, Qt.PenStyle.DashLine)
        if self.field is not None:
            self._polygon(painter, self.field, FIELD_COLOR)
        painter.end()


class MatchDialog(QDialog):
    """The box, the search in it or everywhere, the box itself as the match,
    Draw again, Accept and Cancel. Not modal: the window stays live."""

    search_requested = Signal(object)    # the box, or None for everywhere
    accepted_match = Signal(object)      # the Registration accepted

    def __init__(self, micro: np.ndarray, upper: np.ndarray, *,
                 mirrored: bool, earlier: Registration | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Match the microscope")
        self.micro_size = (micro.shape[1], micro.shape[0])
        self.mirrored = mirrored
        self.earlier = earlier
        self.found: Registration | None = None
        self.searching = False

        self.picture = BoxPicture(upper, self)
        if earlier is not None:
            self.picture.earlier = earlier.field()
        self.picture.box_changed.connect(self._box_changed)

        shown = micro[:, ::-1] if mirrored else micro
        thumb = QLabel(self)
        thumb.setPixmap(_pixmap(np.ascontiguousarray(shown)).scaledToWidth(
            300, Qt.TransformationMode.SmoothTransformation))
        thumb.setToolTip("The microscope's picture now, as it lies in the "
                         "overview.")

        self.help_line = muted_label(
            "Drag a box where the microscope looks.", self)
        self.help_line.setWordWrap(True)
        self.status_line = muted_label("", self)
        self.status_line.setWordWrap(True)

        self.box_button = primary_button("Match in the box", self)
        self.box_button.setToolTip(
            "Look for the microscope's picture in and round the box.")
        self.box_button.clicked.connect(self._match_in_box)
        self.everywhere_button = secondary_button("Search everywhere", self)
        self.everywhere_button.setToolTip(
            "Look for it in the whole overview, without the box.")
        self.everywhere_button.clicked.connect(
            lambda: self._search(None))
        self.use_box_button = secondary_button("Use my box", self)
        self.use_box_button.setToolTip(
            "Take the box as the match, as drawn, nothing looked for.")
        self.use_box_button.clicked.connect(self._use_box)
        self.again_button = secondary_button("Draw again", self)
        self.again_button.setToolTip("Clear the box and what was found.")
        self.again_button.clicked.connect(self._draw_again)
        self.accept_button = primary_button("Accept", self)
        self.accept_button.clicked.connect(self._accept)
        self.cancel_button = secondary_button("Cancel", self)
        self.cancel_button.clicked.connect(self.reject)

        side = QVBoxLayout()
        side.addWidget(QLabel("Microscope now", self))
        side.addWidget(thumb)
        side.addSpacing(8)
        side.addWidget(self.help_line)
        for button in (self.box_button, self.everywhere_button,
                       self.use_box_button, self.again_button):
            side.addWidget(button)
        side.addWidget(self.status_line)
        side.addStretch(1)
        side.addWidget(self.accept_button)
        side.addWidget(self.cancel_button)
        holder = QWidget(self)
        holder.setLayout(side)
        holder.setFixedWidth(320)

        row = QHBoxLayout(self)
        row.addWidget(self.picture, 1)
        row.addWidget(holder)
        self.resize(1300, 760)
        if earlier is not None:
            # The cameras are fixed: the match before is the first guess.
            corners = earlier.field()
            self.picture.set_box((*corners.min(axis=0), *corners.max(axis=0)))
        self._refresh()

    def _box_changed(self) -> None:
        self.found = None
        self._refresh()

    def _refresh(self) -> None:
        box = self.picture.box
        drawn = box is not None and box[2] - box[0] >= 4 \
            and box[3] - box[1] >= 4
        free = not self.searching
        self.box_button.setEnabled(free and drawn)
        self.everywhere_button.setEnabled(free)
        self.use_box_button.setEnabled(free and drawn)
        self.again_button.setEnabled(free)
        self.accept_button.setEnabled(free and self.found is not None)
        self.picture.setEnabled(free)

    def _match_in_box(self) -> None:
        self._search(self.picture.box)

    def _search(self, box) -> None:
        self.searching = True
        self.found = None
        self.picture.set_field(None)
        self.status_line.setText(
            "Looking in the box…" if box is not None
            else "Looking everywhere… about 15 s.")
        self._refresh()
        self.search_requested.emit(box)

    def show_found(self, found) -> None:
        """What the window's search found, a Registration, or the words of
        what it did not."""
        self.searching = False
        if isinstance(found, Registration):
            self.found = found
            self.picture.set_field(found.field())
            self.status_line.setText(
                f"Found: score {found.score:.2f} · scale {found.scale:.3f}"
                f" · turned {found.turn_deg:+.1f}°. Check the yellow outline,"
                " then Accept.")
        else:
            self.status_line.setText(str(found))
        self._refresh()

    def _use_box(self) -> None:
        turn = self.earlier.turn_deg if self.earlier is not None else 0.0
        self.found = box_registration(self.picture.box, self.micro_size,
                                      mirrored=self.mirrored, turn_deg=turn)
        self.picture.set_field(self.found.field())
        self.status_line.setText(
            f"The box as drawn · scale {self.found.scale:.3f} · turned "
            f"{turn:+.1f}°.")
        self._refresh()

    def _draw_again(self) -> None:
        self.picture.set_box(None)
        self.picture.set_field(None)
        self.status_line.setText("")

    def _accept(self) -> None:
        if self.found is None:
            return
        self.accepted_match.emit(self.found)
        self.accept()

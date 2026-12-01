"""On-screen legend box in a corner of the tree view (add-genogram-health-markings).

A child widget of the view's viewport, so it neither scrolls nor zooms with
the chart and is never part of an exported image. Collapsible to its title.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsScene,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.ui.i18n import t


class LegendOverlay(QFrame):
    MARGIN = 10

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("LegendOverlay")
        self.setStyleSheet(
            "#LegendOverlay { background: rgba(255,255,255,235); border: 1px solid #999; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 4)
        layout.setSpacing(2)
        self._toggle = QToolButton()
        self._toggle.setCheckable(True)
        self._toggle.setChecked(True)
        self._toggle.setArrowType(Qt.DownArrow)
        self._toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle.toggled.connect(self._on_toggled)
        layout.addWidget(self._toggle)
        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._image = QLabel()
        self._scroll.setWidget(self._image)
        self._scroll.setWidgetResizable(False)
        layout.addWidget(self._scroll)
        self.entry_count = 0
        self.hide()

    @property
    def expanded(self) -> bool:
        return self._toggle.isChecked()

    def _on_toggled(self, on: bool) -> None:
        self._toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self._scroll.setVisible(on)
        self.reposition()

    def set_entries(self, entries) -> None:  # noqa: ANN001
        from app.ui.widgets.family_tree.legend import COL_W, add_legend_box

        self._toggle.setText(t("legend_title"))
        self.entry_count = len(entries)
        scene = QGraphicsScene()
        items = add_legend_box(scene, entries, 0, 0, COL_W + 20)
        if not items:
            self._image.clear()
            self.reposition()
            return
        rect = items[0].sceneBoundingRect()
        pix = QPixmap(int(rect.width()) + 2, int(rect.height()) + 2)
        pix.fill(QColor("#ffffff"))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing)
        scene.render(painter, QRectF(0, 0, pix.width(), pix.height()), rect)
        painter.end()
        self._image.setPixmap(pix)
        self._image.resize(pix.size())
        self.reposition()

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        pix = self._image.pixmap()
        content_w = pix.width() + 24 if pix is not None and not pix.isNull() else 160
        content_h = pix.height() + 40 if pix is not None and not pix.isNull() else 40
        w = min(content_w, max(160, parent.width() - 2 * self.MARGIN))
        h = 30 if not self.expanded else min(content_h, max(60, parent.height() - 2 * self.MARGIN))
        self.resize(w, h)
        self.move(parent.width() - w - self.MARGIN, parent.height() - h - self.MARGIN)
        self.raise_()

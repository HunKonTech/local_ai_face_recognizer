"""Mouse, wheel, keyboard and context-menu handling for :class:`FamilyTreeView`."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QLineF, Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QApplication, QGraphicsLineItem, QGraphicsView

# Drag payload: the person id as ASCII digits.
PERSON_MIME = "application/x-facelocal-person-id"


class _InteractionMixin:
    """Hit-testing and input handlers; listed before ``QGraphicsView`` in the MRO."""

    def _pid_at(self, view_pos) -> Optional[int]:
        # Explicit bounding-box check is more reliable than itemAt() with
        # BspTreeIndex + QGraphicsItemGroup, which can return a neighbour's item.
        scene_pos = self.mapToScene(view_pos)
        sx, sy = scene_pos.x(), scene_pos.y()
        for pid, group in self._node_items.items():
            gx, gy = group.x(), group.y()
            if gx <= sx <= gx + self.BOX_W and gy <= sy <= gy + self._box_h.get(pid, self.BOX_H):
                return pid
        return None

    def _badge_at(self, view_pos, *, up: bool = False) -> Optional[int]:
        """Person whose collapse badge (ancestor badge if *up*) is under *view_pos*."""
        items = self._up_badge_items if up else self._badge_items
        if not items or not self._show_markers:
            return None
        scene_pos = self.mapToScene(view_pos)
        sx, sy = scene_pos.x(), scene_pos.y()
        size = self.BADGE
        for pid, badge in items.items():
            bx, by = badge.x(), badge.y()
            if bx - 2 <= sx <= bx + size + 2 and by - 2 <= sy <= by + size + 2:
                return pid
        return None

    # --- drag and drop of persons (MIME PERSON_MIME) -------------------

    def _dropped_person(self, event) -> Optional[int]:
        mime = event.mimeData()
        if mime is None or not mime.hasFormat(PERSON_MIME):
            return None
        try:
            return int(bytes(mime.data(PERSON_MIME)).decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            return None

    def dragEnterEvent(self, event) -> None:
        if self._dropped_person(event) is not None:
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if self._dropped_person(event) is not None:
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        pid = self._dropped_person(event)
        if pid is None:
            super().dropEvent(event)
            return
        view_pos = event.position().toPoint()
        self.person_dropped.emit(pid, self._pid_at(view_pos), self.mapToScene(view_pos))
        event.acceptProposedAction()

    def mousePressEvent(self, event) -> None:
        pos = event.position().toPoint()
        if event.button() == Qt.LeftButton:
            badge = self._badge_at(pos)
            if badge is not None:
                self.collapse_toggled.emit(badge)
                event.accept()
                return
            badge = self._badge_at(pos, up=True)
            if badge is not None:
                self.ancestors_toggled.emit(badge)
                event.accept()
                return
        pid = self._pid_at(event.position().toPoint())
        if pid is not None:
            self.person_selected.emit(pid)
            if event.button() == Qt.LeftButton:
                # Drag from a person draws a link line instead of panning.
                self._link_src = pid
                self._link_origin = pos
                self.setDragMode(QGraphicsView.NoDrag)
        super().mousePressEvent(event)

    # --- drag to connect (add-genogram-emotional-lines) -----------------

    def _person_center(self, pid: int):
        group = self._node_items[pid]
        return (group.x() + self.BOX_W / 2, group.y() + self._box_h.get(pid, self.BOX_H) / 2)

    def _update_rubber(self, pos) -> None:
        cx, cy = self._person_center(self._link_src)
        end = self.mapToScene(pos)
        if self._rubber is None:
            self._rubber = QGraphicsLineItem()
            pen = QPen(QColor("#e67e22"))
            pen.setWidthF(2.0)
            pen.setStyle(Qt.DashLine)
            self._rubber.setPen(pen)
            self._rubber.setZValue(50)
            self._scene.addItem(self._rubber)
        self._rubber.setLine(QLineF(cx, cy, end.x(), end.y()))
        target = self._pid_at(pos)
        self._highlight_link_target(target if target != self._link_src else None)

    def _highlight_link_target(self, target) -> None:  # noqa: ANN001
        if target == self._link_target:
            return
        if self._link_target is not None and self._link_target in self._rect_items:
            self._rect_items[self._link_target].setPen(
                self._pen_for(self._link_target, self._node_borders.get(self._link_target))
            )
        self._link_target = target
        if target is not None and target in self._rect_items:
            pen = QPen(QColor("#e67e22"))
            pen.setWidth(3)
            self._rect_items[target].setPen(pen)

    def cancel_link_drag(self) -> None:
        self._highlight_link_target(None)
        if self._rubber is not None:
            self._scene.removeItem(self._rubber)
            self._rubber = None
        self._link_src = None
        self._link_origin = None
        self.setDragMode(QGraphicsView.ScrollHandDrag)

    def mouseReleaseEvent(self, event) -> None:
        src, rubber = self._link_src, self._rubber
        if src is not None and rubber is not None and event.button() == Qt.LeftButton:
            pos = event.position().toPoint()
            target = self._pid_at(pos)
            self.cancel_link_drag()
            event.accept()
            if target is not None and target != src:
                self.link_requested.emit(src, target, self.mapToGlobal(pos))
            return
        if src is not None:
            self.cancel_link_drag()
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._link_src is not None and event.buttons() & Qt.LeftButton:
            pos = event.position().toPoint()
            moved = (pos - self._link_origin).manhattanLength()
            if self._rubber is not None or moved >= QApplication.startDragDistance():
                self._update_rubber(pos)
            event.accept()
            return
        super().mouseMoveEvent(event)
        if event.buttons() != Qt.NoButton:
            return
        pos = event.position().toPoint()
        over = self._badge_at(pos) is not None or self._badge_at(pos, up=True) is not None
        if over != self._pointer_cursor:
            self._pointer_cursor = over
            # Clickable icon: pointing hand; elsewhere the drag-pan hand.
            self.viewport().setCursor(Qt.PointingHandCursor if over else Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        pid = self._pid_at(event.position().toPoint())
        if pid is not None:
            self.person_activated.emit(pid)
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:
        pid = self._pid_at(event.pos())
        if pid is not None:
            self.person_context_menu.emit(pid, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    def wheelEvent(self, event) -> None:
        # Wheel zooms toward the cursor; drag (or scrollbars) pans. Shift+wheel
        # scrolls horizontally for users who prefer that.
        if event.modifiers() & Qt.ShiftModifier:
            super().wheelEvent(event)
            return
        self._zoom(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Escape and self._link_src is not None:
            self.cancel_link_drag()
            return
        if key in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_in()
        elif key in (Qt.Key_Minus, Qt.Key_Underscore):
            self.zoom_out()
        elif key == Qt.Key_0:
            self.reset_zoom()
        else:
            super().keyPressEvent(event)

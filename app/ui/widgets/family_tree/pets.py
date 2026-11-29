"""Pets beside their owners for :class:`FamilyTreeView` (add-genogram-style).

A pet is drawn once, in a strip below its first visible owner (the strip
height is reserved for that generation row, generations are unchanged), as a
dotted diamond with its name, joined by dotted lines to every visible owner.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsSimpleTextItem

from app.ui.widgets.family_tree.style import _TEXT

PET_LINE = QColor("#555555")


def assign_pet_hosts(pets_by_owner: dict, placed: set[int]) -> dict[int, list]:
    """``host owner -> [pets]``: each pet once, at its first placed owner."""
    hosts: dict[int, list] = {}
    seen: set[int] = set()
    for owner in sorted(pets_by_owner):
        for pet in pets_by_owner[owner]:
            if pet.object_id in seen:
                continue
            first = next((o for o in pet.owner_ids if o in placed), None)
            if first is None:
                continue
            seen.add(pet.object_id)
            hosts.setdefault(first, []).append(pet)
    return hosts


class _PetsMixin:
    PET_STRIP = 34
    PET = 16
    PET_STEP = 30

    def _pet_hosts(self, graph, placed: set[int]) -> dict[int, list]:
        if not self._options.show_pets:
            return {}
        return assign_pet_hosts(getattr(graph, "pets", None) or {}, placed)

    def _draw_pets(self, positions) -> None:
        self._pet_items = []
        for host, pets in self._hosts.items():
            if host not in positions:
                continue
            hx, hy = positions[host]
            col_right = hx + self.BOX_W + self._col_pad
            top = hy + self._stack_h.get(host, self.BOX_H) - self.PET_STRIP + 4
            for i, pet in enumerate(pets):
                cx = col_right - self.PET / 2 - 4 - i * self.PET_STEP
                self._draw_pet(pet, cx, top, positions, host)

    def _owner_anchor(self, pid: int, positions) -> tuple[float, float]:
        x, y = positions[pid]
        return x + self.BOX_W / 2, y + self._box_h.get(pid, self.BOX_H)

    def _draw_pet(self, pet, cx: float, top: float, positions, host: int) -> None:
        p = self.PET
        poly = QPolygonF([
            QPointF(cx, top), QPointF(cx + p / 2, top + p / 2),
            QPointF(cx, top + p), QPointF(cx - p / 2, top + p / 2), QPointF(cx, top),
        ])
        path = QPainterPath()
        path.addPolygon(poly)
        if pet.is_deceased:
            path.moveTo(cx - p / 2, top)
            path.lineTo(cx + p / 2, top + p)
            path.moveTo(cx + p / 2, top)
            path.lineTo(cx - p / 2, top + p)
        shape = QGraphicsPathItem(path)
        pen = QPen(PET_LINE)
        pen.setWidthF(1.3)
        pen.setStyle(Qt.DotLine)
        shape.setPen(pen)
        shape.setBrush(QBrush(QColor("#ffffff")))
        shape.setZValue(1)
        self._scene.addItem(shape)
        self._pet_items.append(shape)

        label = QGraphicsSimpleTextItem(pet.name)
        font = label.font()
        font.setPointSize(7)
        label.setFont(font)
        label.setBrush(QBrush(_TEXT))
        r = label.boundingRect()
        label.setPos(cx - r.width() / 2, top + p)
        label.setZValue(1)
        self._scene.addItem(label)
        self._pet_items.append(label)

        for owner in pet.owner_ids:
            if owner not in positions:
                continue
            ox, oy = self._owner_anchor(owner, positions)
            line = QPainterPath()
            if owner == host:
                # Down the column's right margin, clear of the centred label.
                x_edge, y_mid = positions[owner][0] + self.BOX_W, oy - self._box_h.get(owner, self.BOX_H) / 4
                line.moveTo(x_edge, y_mid)
                line.lineTo(cx, y_mid)
                line.lineTo(cx, top)
            else:
                line.moveTo(cx, top)
                line.lineTo(ox, oy)
            item = QGraphicsPathItem(line)
            lp = QPen(PET_LINE)
            lp.setWidthF(1.2)
            lp.setStyle(Qt.DotLine)
            item.setPen(lp)
            item.setZValue(-3)
            self._scene.addItem(item)
            self._pet_items.append(item)

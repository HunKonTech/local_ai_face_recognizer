"""Genogram symbol drawing for :class:`FamilyTreeView` (add-genogram-style).

A person is a small shape (square / circle / diamond, or a gender-identity
shape when the view enables it) with the name and fields as a label block
below. Deceased persons get an X (corner marks when the age at death is
written inside). The index person gets an outer ring; in boxes style a heavy
frame and deceased boxes a cross.
"""

from __future__ import annotations

import re
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsItemGroup,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
)

from app.ui.widgets.family_tree.geometry import _elide
from app.ui.widgets.family_tree.style import _ROLE_PID, _TEXT

SYMBOL_BORDER = QColor("#333333")
INDEX_RING = QColor("#e0a800")
_YEAR = re.compile(r"(\d{4})")


def age_at_death(birth: Optional[str], death: Optional[str]) -> Optional[int]:
    """Whole years between the first 4-digit years of the two dates."""
    b = _YEAR.search(birth or "")
    d = _YEAR.search(death or "")
    if not b or not d:
        return None
    age = int(d.group(1)) - int(b.group(1))
    return age if 0 <= age <= 130 else None


def symbol_kind(node, show_identity: bool) -> str:
    """Shape code: male | female | unknown | trans_male | ... | other."""
    if show_identity and getattr(node, "gender_identity", None):
        return node.gender_identity
    if node.gender in ("male", "female"):
        return node.gender
    return "unknown"


def symbol_path(kind: str, s: float) -> QPainterPath:
    """Outline of a symbol of size *s* at the origin."""
    path = QPainterPath()
    if kind in ("male", "trans_male"):
        path.addRect(QRectF(0, 0, s, s))
    elif kind in ("female", "trans_female", "intersex"):
        path.addEllipse(QRectF(0, 0, s, s))
    elif kind == "nonbinary":
        path.moveTo(0, s)
        path.lineTo(0, s / 2)
        path.arcTo(QRectF(0, 0, s, s), 180, -180)
        path.lineTo(s, s)
        path.closeSubpath()
    else:  # unknown / other: diamond
        path.addPolygon(QPolygonF([
            QPointF(s / 2, 0), QPointF(s, s / 2), QPointF(s / 2, s), QPointF(0, s / 2),
            QPointF(s / 2, 0),
        ]))
    return path


def _inner_path(kind: str, s: float) -> Optional[QPainterPath]:
    path = QPainterPath()
    k = s * 0.4
    o = (s - k) / 2
    if kind == "trans_male":
        path.addEllipse(QRectF(o, o, k, k))
    elif kind == "trans_female":
        path.addRect(QRectF(o, o, k, k))
    elif kind == "intersex":
        path.moveTo(s / 2, 0)
        path.lineTo(s / 2, s)
    else:
        return None
    return path


def wrap_name(name: str, per_line: int = 16, max_lines: int = 2) -> list[str]:
    words, lines, cur = (name or "").split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > per_line:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [_elide(" ".join(lines[max_lines - 1:]), per_line)]
    return [_elide(line, per_line + 2) for line in lines] or [""]


class _NodeSymbolMixin:
    """Genogram symbols, label blocks and index / deceased markers."""

    SYMBOL = 40
    COL_W = 116          # layout column per person in genogram style
    NAME_LINE_H = 15
    FIELD_LINE_H = 13

    # -- label block ----------------------------------------------------

    def _symbol_text_lines(self, node) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for text, role in self._lines_for(node):
            if role == "name":
                out.extend((line, "name") for line in wrap_name(text))
            else:
                out.append((_elide(text, 20), "line"))
        return out

    def _label_width(self, node) -> float:
        """Widest label line under the symbol, in scene units (as drawn)."""
        from PySide6.QtGui import QFont, QFontMetricsF

        widest = 0.0
        for text, role in self._symbol_text_lines(node):
            font = QFont()
            font.setPointSize(9 if role == "name" else 8)
            font.setBold(role == "name")
            widest = max(widest, QFontMetricsF(font).horizontalAdvance(text))
        return widest + 4

    def _symbol_stack_height(self, node) -> float:
        lines = self._symbol_text_lines(node)
        names = sum(1 for _, r in lines if r == "name")
        return self.SYMBOL + 4 + names * self.NAME_LINE_H + (len(lines) - names) * self.FIELD_LINE_H

    # -- drawing --------------------------------------------------------

    def _add_symbol(self, node, x: float, y: float) -> None:
        pid = node.person_id
        s = self.SYMBOL
        kind = symbol_kind(node, self._options.show_gender_identity)
        group = QGraphicsItemGroup()
        group.setData(_ROLE_PID, pid)

        # Layers bottom-up: white fill, (background patterns), health fill,
        # outline + identity mark, deceased mark; the index ring is outside.
        outline_path = symbol_path(kind, s)
        fill = QGraphicsPathItem(outline_path)
        fill.setBrush(QBrush(QColor("#ffffff")))
        fill.setPen(QPen(Qt.NoPen))
        group.addToGroup(fill)
        for item in self._layer_items_under_health(node, kind, s):
            group.addToGroup(item)
        marks = self._health_marks(pid)
        if marks:
            from app.ui.widgets.family_tree.health_fill import health_items

            for item in health_items(outline_path, s, marks, self._options.health_style):
                group.addToGroup(item)
            self._drawn_health.update(m[0] for m in marks)
        shape = QGraphicsPathItem(outline_path)
        shape.setBrush(QBrush(Qt.NoBrush))
        shape.setPen(self._pen_for(pid, SYMBOL_BORDER))
        group.addToGroup(shape)
        self._rect_items[pid] = shape
        self._drawn_kinds.add(kind)
        if getattr(node, "is_deceased", False):
            self._drawn_kinds.add("deceased")
        self._node_borders[pid] = SYMBOL_BORDER

        mark_pen = QPen(SYMBOL_BORDER)
        mark_pen.setWidthF(1.3)
        inner = _inner_path(kind, s)
        if inner is not None:
            item = QGraphicsPathItem(inner)
            item.setPen(mark_pen)
            group.addToGroup(item)
        if kind == "other":
            group.addToGroup(self._centered_text("?", s / 2, s / 2, 11, bold=True))

        if getattr(node, "is_deceased", False):
            self._add_deceased_mark(group, node, s)

        # Label block below the symbol, centred on it.
        ty = s + 4
        for text, role in self._symbol_text_lines(node):
            is_name = role == "name"
            item = self._centered_text(text, s / 2, 0, 9 if is_name else 8, bold=is_name)
            item.setY(ty)
            group.addToGroup(item)
            ty += self.NAME_LINE_H if is_name else self.FIELD_LINE_H

        if not node.is_member:
            group.setOpacity(0.45)
        group.setPos(x, y)
        group.setZValue(1)
        self._scene.addItem(group)
        self._node_items[pid] = group
        bottom = y + self._stack_h.get(pid, s)
        if pid in self._collapsible:
            self._add_badge(pid, x, bottom)
        if pid in self._up_collapsible:
            self._add_badge(pid, x, y, up=True)

    def _apply_half_size(self, pid: int) -> None:
        """Stillbirth linked to this person: symbol at half size with an X."""
        from PySide6.QtWidgets import QGraphicsSimpleTextItem

        group = self._node_items.get(pid)
        if group is None:
            return
        s = self.SYMBOL
        for child in group.childItems():
            if isinstance(child, QGraphicsSimpleTextItem):
                continue
            child.setTransformOriginPoint(s / 2, s)
            child.setScale(0.5)
        node = self._graph.node(pid) if self._graph is not None else None
        if node is not None and not getattr(node, "is_deceased", False):
            path = QPainterPath()
            path.moveTo(s / 4, s / 2)
            path.lineTo(3 * s / 4, s)
            path.moveTo(3 * s / 4, s / 2)
            path.lineTo(s / 4, s)
            cross = QGraphicsPathItem(path)
            pen = QPen(SYMBOL_BORDER)
            pen.setWidthF(1.4)
            cross.setPen(pen)
            group.addToGroup(cross)
        self._drawn_kinds.add("event:stillbirth")

    def _health_marks(self, pid: int) -> tuple:
        """Conditions to draw for *pid* (only when the health layer is on)."""
        if not self._options.show_health or self._graph is None:
            return ()
        return (getattr(self._graph, "conditions", None) or {}).get(pid, ())

    def _layer_items_under_health(self, node, kind: str, s: float) -> list:
        """Hook for layers below the health fill (cultural background, (8))."""
        return []

    def _add_deceased_mark(self, group, node, s: float) -> None:
        pen = QPen(SYMBOL_BORDER)
        pen.setWidthF(1.6)
        age = age_at_death(node.birth_date, node.death_date)
        path = QPainterPath()
        if age is None:
            path.moveTo(0, 0)
            path.lineTo(s, s)
            path.moveTo(s, 0)
            path.lineTo(0, s)
        else:
            c = s * 0.22
            for (x0, y0, dx, dy) in ((0, 0, 1, 1), (s, 0, -1, 1), (0, s, 1, -1), (s, s, -1, -1)):
                path.moveTo(x0, y0)
                path.lineTo(x0 + dx * c, y0 + dy * c)
            group.addToGroup(self._centered_text(str(age), s / 2, s / 2, 9, bold=True))
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        group.addToGroup(item)

    def _centered_text(self, text: str, cx: float, cy: float, size: int, *, bold=False):
        item = QGraphicsSimpleTextItem(text)
        font = item.font()
        font.setPointSize(size)
        font.setBold(bold)
        item.setFont(font)
        item.setBrush(QBrush(_TEXT))
        r = item.boundingRect()
        item.setPos(cx - r.width() / 2, cy - r.height() / 2)
        return item

    # -- markers used by both styles -------------------------------------

    def _add_box_deceased_cross(self, pid: int, x: float, y: float) -> None:
        """Small cross in the box's top-right corner (boxes style)."""
        item = QGraphicsSimpleTextItem("✝")
        font = item.font()
        font.setPointSize(10)
        font.setBold(True)
        item.setFont(font)
        item.setBrush(QBrush(_TEXT))
        r = item.boundingRect()
        item.setPos(x + self.BOX_W - r.width() - 4, y + 2)
        item.setZValue(2)
        item.setData(_ROLE_PID, pid)
        self._scene.addItem(item)
        self._marker_items.append(item)

    def _add_index_marker(self, pid: int, positions) -> None:
        if pid not in positions:
            return
        x, y = positions[pid]
        pen = QPen(INDEX_RING)
        pen.setWidthF(3.0)
        if self._options.is_genogram:
            node = self._graph.node(pid) if self._graph is not None else None
            kind = symbol_kind(node, self._options.show_gender_identity) if node else "unknown"
            pad = 6
            ring = QGraphicsPathItem(symbol_path(kind, self.SYMBOL + 2 * pad))
            ring.setPos(x - pad, y - pad)
        else:
            pad = 5
            h = self._box_h.get(pid, self.BOX_H)
            ring = QGraphicsRectItem(x - pad, y - pad, self.BOX_W + 2 * pad, h + 2 * pad)
        ring.setPen(pen)
        ring.setBrush(QBrush(Qt.NoBrush))
        ring.setZValue(0.9)
        self._scene.addItem(ring)
        self._index_item = ring

"""Health fills inside genogram symbols (add-genogram-health-markings).

*marks* are ``(code, colour, area, status)`` tuples in assigned order.
Classic: illness = left half, substance = bottom half (both: left half +
bottom-right quarter = three quarters); suspected = hatched; remission =
bottom-left quarter plus a vertical (illness) or horizontal (substance) line.
Quadrants: one corner per condition (TL, TR, BL, BR), "+n" for more.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsSimpleTextItem


def _brush(color: str, status: str) -> QBrush:
    c = QColor(color)
    return QBrush(c, Qt.BDiagPattern) if status == "suspected" else QBrush(c)


def _fill(symbol: QPainterPath, rect: QRectF, color: str, status: str) -> QGraphicsPathItem:
    area = QPainterPath()
    area.addRect(rect)
    item = QGraphicsPathItem(symbol.intersected(area))
    item.setBrush(_brush(color, status))
    item.setPen(QPen(Qt.NoPen))
    return item


def _line(x0, y0, x1, y1, color: str) -> QGraphicsPathItem:
    path = QPainterPath()
    path.moveTo(x0, y0)
    path.lineTo(x1, y1)
    item = QGraphicsPathItem(path)
    pen = QPen(QColor(color))
    pen.setWidthF(2.0)
    item.setPen(pen)
    return item


def health_items(symbol: QPainterPath, size: float, marks, style: str = "classic") -> list:
    """Graphics items (relative to the symbol's origin) for *marks*."""
    s = size
    h = s / 2
    marks = list(marks or ())
    if not marks:
        return []
    items: list = []
    if style == "quadrants":
        corners = (QRectF(0, 0, h, h), QRectF(h, 0, h, h), QRectF(0, h, h, h), QRectF(h, h, h, h))
        for (_code, color, _area, status), rect in zip(marks, corners):
            items.append(_fill(symbol, rect, color, status))
        if len(marks) > 4:
            extra = QGraphicsSimpleTextItem(f"+{len(marks) - 4}")
            font = extra.font()
            font.setPointSize(7)
            font.setBold(True)
            extra.setFont(font)
            extra.setPos(s + 2, -2)
            items.append(extra)
        return items

    illness = next((m for m in marks if m[2] == "illness"), None)
    substance = next((m for m in marks if m[2] == "substance"), None)
    quarter_bl = QRectF(0, h, h, h)
    if illness is not None:
        _code, color, _area, status = illness
        if status == "remission":
            items.append(_fill(symbol, quarter_bl, color, "active"))
            items.append(_line(h, 2, h, h, color))
        else:
            items.append(_fill(symbol, QRectF(0, 0, h, s), color, status))
    if substance is not None:
        _code, color, _area, status = substance
        if status == "remission":
            items.append(_fill(symbol, quarter_bl, color, "active"))
            items.append(_line(h, h, s - 2, h, color))
        else:
            rect = QRectF(h, h, h, h) if illness is not None and illness[3] != "remission" \
                else QRectF(0, h, s, h)
            items.append(_fill(symbol, rect, color, status))
    return items

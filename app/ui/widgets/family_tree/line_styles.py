"""Data-driven line styles for couple and parent–child lines (add-genogram-style).

One :class:`LineSpec` per code describes pattern, width, colour and the
decorations drawn at a segment's middle (slashes, X, "?", S/SD/ED tag, a
parallel companion line). The view draws every style with the same painter
(:func:`make_pen` + :func:`add_decorations`), so new codes — e.g. the
emotional lines of a later step — are catalog entries, not drawing code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
)

PINK = "#e0559a"
RED = "#d63031"
GREY = "#9a9a9a"


@dataclass(frozen=True)
class LineSpec:
    pattern: str = "solid"          # solid | dash | thin_dash | dot | dashdot | sparse_dot
    width: float = 2.0
    color: Optional[str] = None     # None = the normal (recolourable) line colour
    slashes: int = 0                # "/" marks across the middle
    reverse_slash: bool = False     # a "\" across the slashes (remarried)
    mark: Optional[str] = None      # "x" | "bold_x" | "?"
    tag: Optional[str] = None       # "S" | "SD" | "ED"
    companion: Optional["LineSpec"] = None  # parallel line beside this one

    @property
    def has_middle_marks(self) -> bool:
        return bool(self.slashes or self.mark or self.tag)


DEFAULT = LineSpec()

COUPLE_LINES: dict[str, LineSpec] = {
    "dating": LineSpec("thin_dash", width=1.2),
    "cohabiting": LineSpec("dash"),
    "engaged": LineSpec("dot"),
    "married": DEFAULT,
    "partnership": LineSpec(width=4.0),
    "unknown": LineSpec("dot", color=GREY, mark="?"),
    "separated_physical": LineSpec("dash", slashes=1),
    "separated_legal": LineSpec(slashes=1),
    "divorced": LineSpec(slashes=2),
    "remarried": LineSpec(slashes=2, reverse_slash=True),
    "annulled": LineSpec(slashes=2, mark="x"),
    "widowed": LineSpec(mark="x"),
    "affair": LineSpec("dash", color=PINK),
    "affair_separated": LineSpec("dash", color=PINK, slashes=1),
    "affair_ended": LineSpec("dash", color=PINK, slashes=2),
    "affair_married": LineSpec(companion=LineSpec("dash", color=PINK)),
    "one_night": LineSpec("sparse_dot", color=PINK),
    "rape": LineSpec(color=RED, mark="bold_x"),
}

PARENT_LINES: dict[str, LineSpec] = {
    "biological": DEFAULT,
    "adopted": LineSpec(companion=LineSpec("dot")),
    "foster": LineSpec("dot"),
    "step": LineSpec("dashdot"),
    "surrogate": LineSpec("dash", tag="S"),
    "sperm_donor": LineSpec("dash", tag="SD"),
    "egg_donor": LineSpec("dash", tag="ED"),
}


def couple_spec(status: Optional[str]) -> LineSpec:
    return COUPLE_LINES.get(status or "", DEFAULT)


def parent_spec(kind: Optional[str]) -> LineSpec:
    return PARENT_LINES.get(kind or "", DEFAULT)


_DASHES = {
    "dash": [5, 3],
    "thin_dash": [4, 4],
    "dot": [1, 2.5],
    "sparse_dot": [1, 6],
    "dashdot": [6, 3, 1, 3],
}


def make_pen(spec: LineSpec, color: QColor, *, highlight: bool = False) -> QPen:
    """Pen for *spec*. Fixed-colour specs keep their colour unless highlighted."""
    c = QColor(spec.color) if (spec.color and not highlight) else color
    width = spec.width + (1.0 if highlight else 0.0)
    pen = QPen(c)
    pen.setWidthF(width)
    dashes = _DASHES.get(spec.pattern)
    if dashes:
        pen.setCapStyle(Qt.FlatCap if spec.pattern not in ("dot", "sparse_dot") else Qt.RoundCap)
        pen.setDashPattern(dashes)
    return pen


def _segment_item(path: QPainterPath, pen: QPen, z: float) -> QGraphicsPathItem:
    item = QGraphicsPathItem(path)
    item.setPen(pen)
    item.setZValue(z)
    return item


def add_decorations(scene, spec: LineSpec, p0, p1, color: QColor, *, z: float = -4) -> list:
    """Draw *spec*'s companion line and middle marks for segment p0→p1.

    Returns the created items (all added to *scene*).
    """
    items: list = []
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length          # along the line
    nx, ny = -uy, ux                          # normal
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    base = QColor(spec.color) if spec.color else color

    if spec.companion is not None:
        off = 4.0
        path = QPainterPath()
        path.moveTo(x0 + nx * off, y0 + ny * off)
        path.lineTo(x1 + nx * off, y1 + ny * off)
        items.append(_segment_item(path, make_pen(spec.companion, color), z))

    pen = QPen(base)
    pen.setWidthF(2.0)
    half = 7.0

    def _stroke(cx, cy, ax, ay):
        path = QPainterPath()
        path.moveTo(cx - ax * half, cy - ay * half)
        path.lineTo(cx + ax * half, cy + ay * half)
        items.append(_segment_item(path, pen, z + 0.5))

    # A "/" leans 60 degrees from the line direction.
    sl = (ux * 0.5 + nx * -0.866, uy * 0.5 + ny * -0.866)
    for i in range(spec.slashes):
        shift = (i - (spec.slashes - 1) / 2) * 6.0
        _stroke(mx + ux * shift, my + uy * shift, *sl)
    if spec.reverse_slash:
        _stroke(mx, my, ux * 0.5 - nx * -0.866, uy * 0.5 - ny * -0.866)
    if spec.mark in ("x", "bold_x"):
        if spec.mark == "bold_x":
            pen = QPen(base)
            pen.setWidthF(3.5)
        cx = mx + ux * (12.0 if spec.slashes else 0.0)
        cy = my + uy * (12.0 if spec.slashes else 0.0)
        d1 = ((ux + nx) / math.sqrt(2), (uy + ny) / math.sqrt(2))
        d2 = ((ux - nx) / math.sqrt(2), (uy - ny) / math.sqrt(2))
        _stroke(cx, cy, *d1)
        _stroke(cx, cy, *d2)
    if spec.mark == "?":
        r = 7.0
        circ = QGraphicsEllipseItem(mx - r, my - r, 2 * r, 2 * r)
        circ.setBrush(QBrush(QColor("#ffffff")))
        circ.setPen(QPen(base, 1.2))
        circ.setZValue(z + 0.5)
        items.append(circ)
        items.append(_centered_text("?", mx, my, base, z + 1))
    if spec.tag:
        label = _centered_text(spec.tag, mx, my, base, z + 1, size=7)
        r = label.boundingRect()
        bg = QGraphicsRectItem(
            mx - r.width() / 2 - 3, my - r.height() / 2 - 1, r.width() + 6, r.height() + 2
        )
        bg.setBrush(QBrush(QColor("#ffffff")))
        bg.setPen(QPen(base, 1))
        bg.setZValue(z + 0.5)
        items.append(bg)
        items.append(label)
    for it in items:
        scene.addItem(it)
    return items


def _centered_text(text: str, cx: float, cy: float, color: QColor, z: float, size: int = 8):
    item = QGraphicsSimpleTextItem(text)
    font = item.font()
    font.setPointSize(size)
    font.setBold(True)
    item.setFont(font)
    item.setBrush(QBrush(color))
    r = item.boundingRect()
    item.setPos(cx - r.width() / 2, cy - r.height() / 2)
    item.setZValue(z)
    return item

"""Emotional line styles and painter (add-genogram-emotional-lines).

Every one of the 40 emotional types is data: parallel strokes (offset,
pattern, colour, zig-zag), an optional arrow head at the affected person and
an optional middle mark. :func:`emotional_items` turns a spec plus two end
points (and a bend for parallel links) into graphics items; the same painter
draws the type picker previews.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsPathItem, QGraphicsRectItem

BLUE = "#3b6fd6"
RED = "#d63031"
DARK_RED = "#a31515"
GREEN = "#27ae60"
GREY = "#8a8a8a"
BLACK = "#222222"
SLATE = "#5d6d85"
INDIGO = "#4b4bd6"


@dataclass(frozen=True)
class Stroke:
    offset: float = 0.0           # perpendicular offset in px
    pattern: str = "solid"        # solid | dash | dot
    color: str = BLUE
    zigzag: Optional[str] = None  # None | "zig" | "dense" | "wave"
    width: float = 1.8


@dataclass(frozen=True)
class EmotionalSpec:
    strokes: tuple[Stroke, ...]
    arrow: Optional[str] = None   # None | "open" | "filled" | "double"
    mark: Optional[str] = None    # None | x | bars | bars_circle | circle | double_circle | circles | small_circles | diamond | boxed_x | many_bars
    mark_color: Optional[str] = None

    @property
    def color(self) -> str:
        return self.mark_color or self.strokes[0].color


def _s(*strokes, arrow=None, mark=None, mark_color=None) -> EmotionalSpec:
    return EmotionalSpec(tuple(strokes), arrow, mark, mark_color)


def _pair(color, pattern="solid"):
    return (Stroke(-2.5, pattern, color), Stroke(2.5, pattern, color))


def _triple(color, pattern="solid"):
    return (Stroke(-4, pattern, color), Stroke(0, pattern, color), Stroke(4, pattern, color))


EMOTIONAL_LINES: dict[str, EmotionalSpec] = {
    # standard
    "connected": _s(Stroke(color=BLUE)),
    "close": _s(*_pair(BLUE)),
    "fused": _s(*_triple(RED)),
    "distant": _s(Stroke(pattern="dash", color=RED)),
    "hostile": _s(Stroke(color=RED, zigzag="zig")),
    "close_hostile": _s(*_pair(BLUE), Stroke(color=RED, zigzag="zig", width=1.4)),
    "emotional_abuse": _s(Stroke(color=RED, zigzag="zig"), arrow="open"),
    "physical_abuse": _s(Stroke(color=RED, zigzag="zig", width=2.4), arrow="filled"),
    "sexual_abuse": _s(*_pair(RED), Stroke(color=RED, zigzag="zig", width=1.4), arrow="filled"),
    "focused_on": _s(Stroke(color=RED), arrow="filled"),
    "focused_on_negatively": _s(Stroke(color=RED), Stroke(color=RED, zigzag="wave", width=1.4),
                                arrow="filled"),
    "caretaker": _s(Stroke(color=RED), arrow="double"),
    "cutoff": _s(Stroke(color=RED), mark="bars"),
    "cutoff_repaired": _s(Stroke(color=BLUE), mark="bars_circle"),
    # extended
    "indifferent": _s(Stroke(pattern="dot", color=GREY)),
    "never_met": _s(Stroke(pattern="dot", color=GREY), mark="x"),
    # positive
    "harmony": _s(Stroke(color=GREEN)),
    "friendship": _s(*_pair(GREEN)),
    "love": _s(Stroke(color=GREEN), mark="circle"),
    "in_love": _s(Stroke(color=GREEN), mark="double_circle"),
    "attachment": _s(Stroke(color=GREEN), mark="circles"),
    "limerence": _s(Stroke(color=SLATE), arrow="open", mark="small_circles"),
    # hostility and violence
    "conflict": _s(*_pair(RED, "dash")),
    "hatred": _s(*_triple(RED, "dash")),
    "distrust": _s(Stroke(color=BLACK), mark="many_bars"),
    "distant_hostile": _s(Stroke(pattern="dash", color=RED, zigzag="zig")),
    "fused_conflict": _s(*_pair(RED), Stroke(color=RED, zigzag="zig", width=1.4)),
    "fused_hostile": _s(Stroke(-4, color=RED), Stroke(4, color=RED),
                        Stroke(color=RED, zigzag="zig", width=1.4)),
    "violence": _s(Stroke(color=RED, zigzag="dense", width=2.2)),
    "distant_violent": _s(Stroke(color=DARK_RED, zigzag="dense", width=2.2)),
    "close_violent": _s(*_pair(BLUE), Stroke(color=RED, zigzag="dense", width=1.6)),
    "fused_violent": _s(Stroke(-4, color=RED), Stroke(4, color=RED),
                        Stroke(color=RED, zigzag="dense", width=1.6)),
    # abuse and control
    "abuse": _s(Stroke(color=BLACK, zigzag="zig", width=2.2), arrow="filled", mark_color=BLUE),
    "physical_neglect": _s(Stroke(pattern="dash", color=BLUE), arrow="open"),
    "emotional_neglect": _s(Stroke(pattern="dot", color=BLUE), arrow="open"),
    "manipulative": _s(Stroke(pattern="dash", color=RED), arrow="open", mark="x"),
    "controlling": _s(Stroke(color=RED), arrow="open", mark="boxed_x"),
    # attention
    "jealous": _s(Stroke(color=RED), arrow="open", mark="diamond"),
    "admirer": _s(Stroke(color=SLATE), arrow="open", mark="circle"),
    "influence": _s(Stroke(color=INDIGO), arrow="open"),
}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def _sample(p0, p1, bend: float, step: float = 3.0):
    """Points and unit normals along a quadratic curve from p0 to p1."""
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length
    cx, cy = (x0 + x1) / 2 + nx * bend * 2, (y0 + y1) / 2 + ny * bend * 2
    n = max(8, int(length / step))
    pts, normals = [], []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        px = u * u * x0 + 2 * u * t * cx + t * t * x1
        py = u * u * y0 + 2 * u * t * cy + t * t * y1
        tx = 2 * u * (cx - x0) + 2 * t * (x1 - cx)
        ty = 2 * u * (cy - y0) + 2 * t * (y1 - cy)
        tl = math.hypot(tx, ty) or 1.0
        pts.append((px, py))
        normals.append((-ty / tl, tx / tl))
    return pts, normals


def _stroke_path(stroke: Stroke, pts, normals, length: float) -> QPainterPath:
    path = QPainterPath()
    amp = {"zig": 4.0, "dense": 3.0, "wave": 2.5}.get(stroke.zigzag or "", 0.0)
    period = {"zig": 10.0, "dense": 5.0, "wave": 12.0}.get(stroke.zigzag or "", 1.0)
    dist = 0.0
    prev = None
    for i, ((x, y), (nx, ny)) in enumerate(zip(pts, normals)):
        if prev is not None:
            dist += math.hypot(x - prev[0], y - prev[1])
        prev = (x, y)
        off = stroke.offset
        if amp and 6 < dist < length - 10:
            phase = (dist / period) % 1.0
            if stroke.zigzag == "wave":
                off += amp * math.sin(phase * 2 * math.pi)
            else:
                off += amp * (4 * abs(phase - 0.5) - 1)
        px, py = x + nx * off, y + ny * off
        if i == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    return path


_DASH = {"dash": [5, 3], "dot": [1, 2.5]}


def _pen(color: str, width: float, pattern: str = "solid") -> QPen:
    pen = QPen(QColor(color))
    pen.setWidthF(width)
    if pattern in _DASH:
        pen.setDashPattern(_DASH[pattern])
        pen.setCapStyle(Qt.RoundCap if pattern == "dot" else Qt.FlatCap)
    return pen


def emotional_items(spec: EmotionalSpec, p0, p1, *, bend: float = 0.0, z: float = 3.0) -> list:
    """Graphics items (not yet added to a scene) for one link p0 -> p1."""
    pts, normals = _sample(p0, p1, bend)
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    items: list = []
    for stroke in spec.strokes:
        item = QGraphicsPathItem(_stroke_path(stroke, pts, normals, length))
        item.setPen(_pen(stroke.color, stroke.width, stroke.pattern))
        items.append(item)

    # Arrow head at p1 (the affected person), along the curve's end tangent.
    if spec.arrow:
        (ex, ey), (bx, by) = pts[-1], pts[-4]
        ang = math.atan2(ey - by, ex - bx)
        size = 10.0
        heads = [0.0] if spec.arrow != "double" else [0.0, 7.0]
        for back in heads:
            tx, ty = ex - math.cos(ang) * back, ey - math.sin(ang) * back
            left = (tx - size * math.cos(ang - 0.45), ty - size * math.sin(ang - 0.45))
            right = (tx - size * math.cos(ang + 0.45), ty - size * math.sin(ang + 0.45))
            path = QPainterPath()
            if spec.arrow == "filled":
                path.addPolygon(QPolygonF([QPointF(*left), QPointF(tx, ty), QPointF(*right),
                                           QPointF(*left)]))
            else:
                path.moveTo(*left)
                path.lineTo(tx, ty)
                path.lineTo(*right)
            head = QGraphicsPathItem(path)
            head.setPen(_pen(spec.color, 1.8))
            if spec.arrow == "filled":
                head.setBrush(QBrush(QColor(spec.color)))
            items.append(head)

    if spec.mark:
        mid = len(pts) // 2
        items.extend(_mark_items(spec, pts[mid], normals[mid]))
    for it in items:
        it.setZValue(z)
    return items


def _mark_items(spec: EmotionalSpec, at, normal) -> list:
    (mx, my), (nx, ny) = at, normal
    ux, uy = ny, -nx  # along the line
    color = spec.mark_color or spec.strokes[0].color
    pen = _pen(color, 1.8)
    white = QBrush(QColor("#ffffff"))
    out: list = []

    def bar(shift: float, half: float = 6.0):
        cx, cy = mx + ux * shift, my + uy * shift
        path = QPainterPath()
        path.moveTo(cx - nx * half, cy - ny * half)
        path.lineTo(cx + nx * half, cy + ny * half)
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        out.append(item)

    def circle(shift: float, r: float = 5.0):
        cx, cy = mx + ux * shift, my + uy * shift
        item = QGraphicsEllipseItem(cx - r, cy - r, 2 * r, 2 * r)
        item.setPen(pen)
        item.setBrush(white)
        out.append(item)

    def cross(cx, cy, half=5.0):
        path = QPainterPath()
        for sx, sy in ((1, 1), (1, -1)):
            path.moveTo(cx - half * sx, cy - half * sy)
            path.lineTo(cx + half * sx, cy + half * sy)
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        out.append(item)

    m = spec.mark
    if m == "bars":
        bar(-3)
        bar(3)
    elif m == "bars_circle":
        bar(-8)
        circle(0, 4)
        bar(8)
    elif m == "many_bars":
        for s in (-12, -6, 0, 6, 12):
            bar(s, 5)
    elif m == "circle":
        circle(0)
    elif m == "double_circle":
        circle(-3)
        circle(3)
    elif m == "circles":
        for s in (-15, -5, 5, 15):
            circle(s, 4)
    elif m == "small_circles":
        circle(-4, 3)
        circle(4, 3)
    elif m == "x":
        cross(mx, my)
    elif m == "diamond":
        d = 5.0
        path = QPainterPath()
        path.addPolygon(QPolygonF([
            QPointF(mx + ux * d, my + uy * d), QPointF(mx + nx * d, my + ny * d),
            QPointF(mx - ux * d, my - uy * d), QPointF(mx - nx * d, my - ny * d),
            QPointF(mx + ux * d, my + uy * d),
        ]))
        item = QGraphicsPathItem(path)
        item.setPen(pen)
        item.setBrush(white)
        out.append(item)
    elif m == "boxed_x":
        box = QGraphicsRectItem(mx - 6, my - 6, 12, 12)
        box.setPen(pen)
        box.setBrush(white)
        out.append(box)
        cross(mx, my, 4)
    return out


def preview_pixmap(code: str, width: int = 64, height: int = 16):
    """Small pixmap of a type's line for pickers."""
    from PySide6.QtGui import QPainter, QPixmap
    from PySide6.QtWidgets import QGraphicsScene

    pix = QPixmap(width, height)
    pix.fill(QColor("#ffffff"))
    scene = QGraphicsScene()
    for it in emotional_items(EMOTIONAL_LINES[code], (4, height / 2), (width - 4, height / 2)):
        scene.addItem(it)
    from PySide6.QtCore import QRectF

    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)
    rect = QRectF(0, 0, width, height)
    scene.render(painter, rect, rect)
    painter.end()
    return pix

"""Family context layers for :class:`FamilyTreeView` (add-genogram-family-context).

* Birth events become synthetic child nodes (negative ids) for the layout, so
  they sit among the siblings in date order; they are drawn as small marks
  and are never selectable persons.
* A stillbirth linked to a person draws that person half-size with an X.
* Twins: sibling order keys keep a set adjacent (lines are in connectors).
* Cultural background patterns fill the symbol under the health layer.
* Households: rounded frames, or a dashed connector when a frame would
  enclose others.
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
)

from app.ui.widgets.family_tree.style import _LINE

_QT_PATTERNS = {
    "horizontal": Qt.HorPattern,
    "vertical": Qt.VerPattern,
    "diagonal_right": Qt.BDiagPattern,
    "diagonal_left": Qt.FDiagPattern,
    "grid": Qt.CrossPattern,
    "checkerboard": Qt.Dense4Pattern,
}


def pattern_brush(pattern: str, color: str) -> QBrush:
    """Brush for one of the 9 background patterns."""
    c = QColor(color)
    if pattern in _QT_PATTERNS:
        return QBrush(c, _QT_PATTERNS[pattern])
    # Textures for dots / waves / braid (12x12 tiles).
    pix = QPixmap(12, 12)
    pix.fill(Qt.transparent)
    from PySide6.QtGui import QPainter

    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(c, 1.2)
    p.setPen(pen)
    if pattern == "dots":
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(3, 3), 1.3, 1.3)
        p.drawEllipse(QPointF(9, 9), 1.3, 1.3)
    elif pattern == "waves":
        path = QPainterPath()
        path.moveTo(0, 6)
        path.cubicTo(3, 2, 9, 10, 12, 6)
        p.drawPath(path)
    else:  # braid
        path = QPainterPath()
        path.moveTo(0, 0)
        path.cubicTo(6, 4, 6, 8, 12, 12)
        path.moveTo(12, 0)
        path.cubicTo(6, 4, 6, 8, 0, 12)
        p.drawPath(path)
    p.end()
    return QBrush(pix)


class _FamilyContextMixin:
    EVENT_SIZE = 16

    # -- graph preparation ------------------------------------------------

    def _with_event_nodes(self, graph):
        """Copy of *graph* with synthetic event children (negative ids)."""
        self._event_info = {}
        self._half_size = set()
        events = getattr(graph, "events", None) or []
        if not (self._options.show_birth_events and events):
            return graph
        from app.services.family_tree_service import FamilyTreeNode

        nodes = dict(graph.nodes)
        for e in events:
            if e.outcome == "stillbirth" and e.person_id is not None:
                if e.person_id in nodes:
                    self._half_size.add(e.person_id)
                    continue
            parents = tuple(p for p in (e.mother_id, e.father_id) if p in nodes)
            if not parents:
                continue
            eid = -int(e.id)
            gen = max(nodes[p].generation for p in parents) + 1
            nodes[eid] = FamilyTreeNode(
                eid, "", gen, parents, (), (), birth_date=e.event_date, gender=e.sex,
            )
            for p in parents:
                nodes[p] = replace(nodes[p], child_ids=tuple(nodes[p].child_ids) + (eid,))
            self._event_info[eid] = e
        return replace(graph, nodes=nodes)

    def _sibling_keys(self, graph) -> dict:
        """Twins: one shared sort key per set (earliest birth date), then set id."""
        if not self._options.show_twins:
            return {}
        twins = getattr(graph, "twins", None) or {}
        by_set: dict[int, list] = {}
        for pid, (set_id, _kind) in twins.items():
            node = graph.node(pid)
            if node is not None:
                by_set.setdefault(set_id, []).append(node)
        out = {}
        for set_id, members in by_set.items():
            first = min((m.birth_date or "~") for m in members)
            for m in members:
                out[m.person_id] = (first, f"\x00twin{set_id:08d}", m.person_id)
        return out

    # -- drawing ----------------------------------------------------------

    def _add_event_mark(self, eid: int, x: float, y: float) -> None:
        e = self._event_info.get(eid)
        if e is None:
            return
        cx = x + self.BOX_W / 2
        s = self.EVENT_SIZE
        pen = QPen(QColor("#333333"))
        pen.setWidthF(1.4)
        items = []
        if e.outcome == "pregnancy":
            path = QPainterPath()
            path.addPolygon(QPolygonF([QPointF(cx, y), QPointF(cx + s / 2, y + s),
                                       QPointF(cx - s / 2, y + s), QPointF(cx, y)]))
            tri = QGraphicsPathItem(path)
            tri.setPen(pen)
            tri.setBrush(QBrush(QColor("#ffffff")))
            items.append(tri)
        elif e.outcome == "miscarriage":
            stem = QPainterPath()
            stem.moveTo(cx, y)
            stem.lineTo(cx, y + s - 6)
            line = QGraphicsPathItem(stem)
            line.setPen(pen)
            dot = QGraphicsEllipseItem(cx - 4, y + s - 8, 8, 8)
            dot.setBrush(QBrush(QColor("#333333")))
            dot.setPen(pen)
            items += [line, dot]
        elif e.outcome == "abortion":
            path = QPainterPath()
            path.moveTo(cx - 5, y + 2)
            path.lineTo(cx + 5, y + 12)
            path.moveTo(cx + 5, y + 2)
            path.lineTo(cx - 5, y + 12)
            items.append(QGraphicsPathItem(path))
            items[-1].setPen(pen)
        else:  # stillbirth: half-size symbol with an X
            from app.ui.widgets.family_tree.node_symbol import symbol_path

            kind = e.sex if e.sex in ("male", "female") else "unknown"
            half = 20.0
            shape = QGraphicsPathItem(symbol_path(kind, half))
            shape.setPen(pen)
            shape.setBrush(QBrush(QColor("#ffffff")))
            shape.setPos(cx - half / 2, y)
            cross = QPainterPath()
            cross.moveTo(0, 0)
            cross.lineTo(half, half)
            cross.moveTo(half, 0)
            cross.lineTo(0, half)
            x_item = QGraphicsPathItem(cross)
            x_item.setPen(pen)
            x_item.setPos(cx - half / 2, y)
            items += [shape, x_item]
        for it in items:
            it.setZValue(1)
            self._scene.addItem(it)
            self._event_items.append(it)
        self._drawn_kinds.add(f"event:{e.outcome}")

    def _layer_items_under_health(self, node, kind: str, s: float) -> list:
        """Background pattern stripes (vertical) inside the symbol outline."""
        if not self._options.show_backgrounds or self._graph is None:
            return []
        marks = (getattr(self._graph, "backgrounds", None) or {}).get(node.person_id, ())
        if not marks:
            return []
        from app.ui.widgets.family_tree.node_symbol import symbol_path

        outline = symbol_path(kind, s)
        n = len(marks)
        items = []
        for i, (bid, _name, pattern, color) in enumerate(marks):
            stripe = QPainterPath()
            stripe.addRect(QRectF(i * s / n, 0, s / n, s))
            item = QGraphicsPathItem(outline.intersected(stripe))
            item.setBrush(pattern_brush(pattern, color))
            item.setPen(QPen(Qt.NoPen))
            items.append(item)
            self._drawn_backgrounds.add(bid)
        return items

    def _add_background_swatches(self, group, pid: int) -> None:
        """Boxes style: small pattern swatches, top-left."""
        if not self._options.show_backgrounds or self._graph is None:
            return
        marks = (getattr(self._graph, "backgrounds", None) or {}).get(pid, ())
        for i, (bid, _name, pattern, color) in enumerate(marks[:4]):
            sw = QGraphicsRectItem(4 + i * 14, 4, 12, 12)
            sw.setBrush(pattern_brush(pattern, color))
            sw.setPen(QPen(QColor(color), 1))
            group.addToGroup(sw)
            self._drawn_backgrounds.add(bid)

    def _draw_households(self, positions) -> None:
        from app.services.family_context_service import members_in_year

        self._household_items = []
        if not self._options.show_households or self._graph is None:
            return
        rects = {
            pid: QRectF(x - 4, y - 4, self.BOX_W + 8, self._stack_h.get(pid, self.BOX_H) + 8)
            for pid, (x, y) in positions.items() if pid > 0
        }
        for hh in getattr(self._graph, "households", None) or []:
            members = [p for p in members_in_year(hh, self._options.at_year) if p in rects]
            if len(members) < 2:
                continue
            box = QRectF(rects[members[0]])
            for m in members[1:]:
                box = box.united(rects[m])
            others = [r for p, r in rects.items() if p not in members and r.intersects(box)]
            color = QColor(hh.color)
            if not others:
                path = QPainterPath()
                path.addRoundedRect(box.adjusted(-4, -4, 4, 4), 14, 14)
                item = QGraphicsPathItem(path)
                pen = QPen(color, 2)
            else:
                centres = sorted((rects[m].center() for m in members), key=lambda p: p.x())
                path = QPainterPath()
                path.moveTo(centres[0])
                for c in centres[1:]:
                    path.lineTo(c)
                item = QGraphicsPathItem(path)
                pen = QPen(color, 1.2)
                pen.setStyle(Qt.DashLine)
            item.setPen(pen)
            item.setZValue(-6)
            item.setToolTip(hh.name or "")
            self._scene.addItem(item)
            self._household_items.append(item)
            self._drawn_kinds.add("household")


__all__ = ["_FamilyContextMixin", "pattern_brush", "_LINE"]

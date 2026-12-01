"""Legend of the notations a chart uses (add-genogram-health-markings).

:func:`collect_legend` reads what the view drew in its last ``set_graph``;
:func:`add_legend_box` lays the entries out in a framed box (used under the
chart for exports and on its own scene for the on-screen overlay). Later
steps add sections by appending a collector to :data:`LEGEND_SECTIONS`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
)

from app.ui.i18n import t

log = logging.getLogger(__name__)

SAMPLE_W, SAMPLE_H = 40.0, 16.0
ROW_H = 22.0
COL_W = 230.0
PAD = 10.0


@dataclass(frozen=True)
class LegendEntry:
    section: str            # i18n key of the section title
    key: str                # unique within the section
    label: str
    sample: Callable        # (x, y) -> list[QGraphicsItem], drawn in a 40x16 box


# -- samples ---------------------------------------------------------------


def _shape_sample(kind: str, deceased: bool = False, ring: bool = False):
    from app.ui.widgets.family_tree.node_symbol import _inner_path, symbol_path

    def draw(x, y):
        s = 14.0
        ox, oy = x + (SAMPLE_W - s) / 2, y + (SAMPLE_H - s) / 2
        items = []
        shape = QGraphicsPathItem(symbol_path(kind, s))
        shape.setPen(QPen(QColor("#333333"), 1.2))
        shape.setBrush(QBrush(QColor("#ffffff")))
        shape.setPos(ox, oy)
        items.append(shape)
        inner = _inner_path(kind, s)
        if inner is not None:
            it = QGraphicsPathItem(inner)
            it.setPen(QPen(QColor("#333333"), 1))
            it.setPos(ox, oy)
            items.append(it)
        if deceased:
            p = QPainterPath()
            p.moveTo(0, 0)
            p.lineTo(s, s)
            p.moveTo(s, 0)
            p.lineTo(0, s)
            it = QGraphicsPathItem(p)
            it.setPen(QPen(QColor("#333333"), 1.2))
            it.setPos(ox, oy)
            items.append(it)
        if ring:
            r = QGraphicsPathItem(symbol_path(kind, s + 6))
            r.setPen(QPen(QColor("#e0a800"), 2))
            r.setPos(ox - 3, oy - 3)
            items.append(r)
        return items
    return draw


def _line_sample(spec):
    from app.ui.widgets.family_tree.line_styles import add_decorations, make_pen

    def draw(x, y):
        p0, p1 = (x + 2, y + SAMPLE_H / 2), (x + SAMPLE_W - 2, y + SAMPLE_H / 2)
        path = QPainterPath()
        path.moveTo(*p0)
        path.lineTo(*p1)
        item = QGraphicsPathItem(path)
        item.setPen(make_pen(spec, QColor("#7a7a7a")))
        items = [item]

        class _Collect:
            def addItem(self, it):  # noqa: N802 - mimics QGraphicsScene
                items.append(it)

        if spec.has_middle_marks or spec.companion is not None:
            add_decorations(_Collect(), spec, p0, p1, QColor("#7a7a7a"))
        return items
    return draw


def _emotional_sample(code: str):
    from app.ui.widgets.family_tree.emotional_styles import EMOTIONAL_LINES, emotional_items

    def draw(x, y):
        return emotional_items(EMOTIONAL_LINES[code], (x + 2, y + SAMPLE_H / 2),
                               (x + SAMPLE_W - 2, y + SAMPLE_H / 2))
    return draw


def _dashed_sample(color: str):
    def draw(x, y):
        path = QPainterPath()
        path.moveTo(x + 2, y + SAMPLE_H / 2)
        path.lineTo(x + SAMPLE_W - 2, y + SAMPLE_H / 2)
        item = QGraphicsPathItem(path)
        pen = QPen(QColor(color), 2)
        pen.setStyle(Qt.DashLine)
        item.setPen(pen)
        return [item]
    return draw


def _pet_sample(x, y):
    c = (x + SAMPLE_W / 2, y + SAMPLE_H / 2)
    d = 7.0
    path = QPainterPath()
    path.addPolygon(QPolygonF([QPointF(c[0], c[1] - d), QPointF(c[0] + d, c[1]),
                               QPointF(c[0], c[1] + d), QPointF(c[0] - d, c[1]),
                               QPointF(c[0], c[1] - d)]))
    item = QGraphicsPathItem(path)
    pen = QPen(QColor("#555555"), 1.2)
    pen.setStyle(Qt.DotLine)
    item.setPen(pen)
    return [item]


def _fill_sample(color: str, hatched: bool = False):
    def draw(x, y):
        r = QGraphicsRectItem(x + (SAMPLE_W - 14) / 2, y + 1, 14, 14)
        r.setBrush(QBrush(QColor(color), Qt.BDiagPattern if hatched else Qt.SolidPattern))
        r.setPen(QPen(QColor("#333333"), 1))
        return [r]
    return draw


# -- collectors ------------------------------------------------------------


def _persons(view) -> list[LegendEntry]:
    out = []
    names = {"male": "lg_male", "female": "lg_female", "unknown": "lg_unknown",
             "trans_male": "gi_trans_male", "trans_female": "gi_trans_female",
             "nonbinary": "gi_nonbinary", "intersex": "gi_intersex", "other": "gi_other"}
    for kind in ("male", "female", "unknown", "trans_male", "trans_female", "nonbinary",
                 "intersex", "other"):
        if kind in view._drawn_kinds:
            out.append(LegendEntry("lg_persons", kind, t(names[kind]), _shape_sample(kind)))
    if "deceased" in view._drawn_kinds:
        out.append(LegendEntry("lg_persons", "deceased", t("lg_deceased"),
                               _shape_sample("male", deceased=True)))
    if view._index_id is not None:
        out.append(LegendEntry("lg_persons", "index", t("lg_index"),
                               _shape_sample("male", ring=True)))
    if view._pet_items:
        out.append(LegendEntry("lg_persons", "pet", t("lg_pet"), _pet_sample))
    return out


def _lines(view) -> list[LegendEntry]:
    from app.ui.widgets.family_tree.line_styles import COUPLE_LINES, PARENT_LINES

    couple_codes, parent_codes = set(), set()
    for it in view._connector_items:
        spec = it.get("spec")
        if spec is None:
            continue
        table, bucket = (COUPLE_LINES, couple_codes) if it["kind"] == "spouse" else (
            PARENT_LINES, parent_codes)
        if it["kind"] != "spouse" and it.get("role") != "childdrop":
            continue
        code = next((c for c, s in table.items() if s == spec), None)
        if code:
            bucket.add(code)
    out = []
    for code in COUPLE_LINES:
        if code in couple_codes:
            out.append(LegendEntry("lg_couples", code, t(f"cs_{code}"),
                                   _line_sample(COUPLE_LINES[code])))
    for code in PARENT_LINES:
        if code in parent_codes:
            out.append(LegendEntry("lg_parents", code, t(f"pk_{code}"),
                                   _line_sample(PARENT_LINES[code])))
    return out


def _emotional(view) -> list[LegendEntry]:
    from app.db.genogram_models import EMOTIONAL_TYPES

    drawn = getattr(view, "_drawn_emotional", set())
    out = [LegendEntry("lg_emotional", code, t(f"et_{code}"), _emotional_sample(code))
           for code in EMOTIONAL_TYPES if code in drawn]
    if view._friend_items:
        out.append(LegendEntry("lg_other", "acquaintance", t("lg_acquaintance"),
                               _dashed_sample("#16a085")))
    return out


def _health(view) -> list[LegendEntry]:
    if not view._drawn_health:
        return []
    from app.db.database import session_scope
    from app.services.health_service import HealthService
    from app.ui.i18n import current_language

    lang = current_language()
    try:
        with session_scope() as s:
            catalog = {c.code: c for c in HealthService(s).catalog()}
    except Exception:  # noqa: BLE001
        log.exception("legend: could not read conditions")
        return []
    return [
        LegendEntry("lg_health", code, c.name(lang), _fill_sample(c.color))
        for code, c in catalog.items() if code in view._drawn_health
    ]


LEGEND_SECTIONS: list[Callable] = [_persons, _lines, _emotional, _health]


def collect_legend(view) -> list[LegendEntry]:
    entries: list[LegendEntry] = []
    for collector in LEGEND_SECTIONS:
        try:
            entries.extend(collector(view))
        except Exception:  # noqa: BLE001 - the legend must never break drawing
            log.exception("legend collector failed")
    return entries


def add_legend_box(scene, entries: list[LegendEntry], left: float, top: float,
                   max_width: float) -> list:
    """Framed legend box at (left, top); returns the added items."""
    if not entries:
        return []
    cols = max(1, min(4, int((max_width - 2 * PAD) // COL_W)))  # readable: at most 4 columns
    sections: dict[str, list[LegendEntry]] = {}
    for e in entries:
        sections.setdefault(e.section, []).append(e)
    # Flatten into rows: a section title then its entries.
    rows: list = []
    for sec, items in sections.items():
        rows.append(("title", sec))
        rows.extend(("entry", e) for e in items)
    per_col = max(1, -(-len(rows) // cols))
    items_out: list = []
    title = QGraphicsSimpleTextItem(t("legend_title"))
    f = title.font()
    f.setPointSize(11)
    f.setBold(True)
    title.setFont(f)
    title.setPos(left + PAD, top + PAD)
    items_out.append(title)
    y0 = top + PAD + 24
    max_row = 0
    for i, (kind, val) in enumerate(rows):
        col, row = divmod(i, per_col)
        x = left + PAD + col * COL_W
        y = y0 + row * ROW_H
        max_row = max(max_row, row)
        if kind == "title":
            txt = QGraphicsSimpleTextItem(t(val))
            ft = txt.font()
            ft.setBold(True)
            ft.setPointSize(9)
            txt.setFont(ft)
            txt.setPos(x, y)
            items_out.append(txt)
            continue
        items_out.extend(val.sample(x, y))
        txt = QGraphicsSimpleTextItem(val.label)
        ft = txt.font()
        ft.setPointSize(9)
        txt.setFont(ft)
        txt.setPos(x + SAMPLE_W + 8, y)
        items_out.append(txt)
    used_cols = min(cols, -(-len(rows) // per_col))
    width = 2 * PAD + used_cols * COL_W
    height = (y0 - top) + (max_row + 1) * ROW_H + PAD
    frame = QGraphicsRectItem(QRectF(left, top, width, height))
    frame.setPen(QPen(QColor("#888888"), 1))
    frame.setBrush(QBrush(QColor("#ffffff")))
    frame.setZValue(19)
    for it in items_out:
        it.setZValue(20)
    items_out.insert(0, frame)
    for it in items_out:
        scene.addItem(it)
    return items_out


# -- family context (add-genogram-family-context) ---------------------------


def _event_sample(outcome: str):
    def draw(x, y):
        from PySide6.QtWidgets import QGraphicsScene

        from app.services.family_context_service import BirthEventInfo

        holder = type("H", (), {})()
        scene = QGraphicsScene()
        holder._scene = scene
        holder._event_items = []
        holder._drawn_kinds = set()
        holder.BOX_W = SAMPLE_W
        holder.EVENT_SIZE = 14
        holder._event_info = {-1: BirthEventInfo(1, None, None, outcome, None, None, None,
                                                 None, None)}
        from app.ui.widgets.family_tree.family_context import _FamilyContextMixin

        _FamilyContextMixin._add_event_mark(holder, -1, x, y)
        items = list(holder._event_items)
        for it in items:
            scene.removeItem(it)
        return items
    return draw


def _twin_sample(kind: str):
    def draw(x, y):
        ax, top = x + SAMPLE_W / 2, y
        path = QPainterPath()
        path.moveTo(ax, top)
        path.lineTo(x + 8, y + SAMPLE_H)
        path.moveTo(ax, top)
        path.lineTo(x + SAMPLE_W - 8, y + SAMPLE_H)
        if kind == "identical":
            path.moveTo(ax - 6, top + SAMPLE_H * 0.45)
            path.lineTo(ax + 6, top + SAMPLE_H * 0.45)
        item = QGraphicsPathItem(path)
        item.setPen(QPen(QColor("#7a7a7a"), 1.6))
        return [item]
    return draw


def _pattern_sample(pattern: str, color: str):
    def draw(x, y):
        from app.ui.widgets.family_tree.family_context import pattern_brush

        r = QGraphicsRectItem(x + (SAMPLE_W - 16) / 2, y, 16, 16)
        r.setBrush(pattern_brush(pattern, color))
        r.setPen(QPen(QColor(color), 1))
        return [r]
    return draw


def _household_sample(x, y):
    path = QPainterPath()
    path.addRoundedRect(QRectF(x + 4, y + 1, SAMPLE_W - 8, SAMPLE_H - 2), 6, 6)
    item = QGraphicsPathItem(path)
    item.setPen(QPen(QColor("#1f77b4"), 2))
    return [item]


def _family_context(view) -> list[LegendEntry]:
    out = []
    for outcome in ("pregnancy", "miscarriage", "abortion", "stillbirth"):
        if f"event:{outcome}" in view._drawn_kinds:
            out.append(LegendEntry("lg_context", f"event_{outcome}", t(f"po_{outcome}"),
                                   _event_sample(outcome)))
    for kind in ("fraternal", "identical", "unknown"):
        if any(k == kind for _a, k, _m in getattr(view, "_twin_groups", [])):
            out.append(LegendEntry("lg_context", f"twins_{kind}", t(f"tw_{kind}"),
                                   _twin_sample(kind)))
    drawn = getattr(view, "_drawn_backgrounds", set())
    if drawn and view._graph is not None:
        seen = {}
        for marks in (getattr(view._graph, "backgrounds", None) or {}).values():
            for bid, name, pattern, color in marks:
                if bid in drawn:
                    seen[bid] = (name, pattern, color)
        for bid, (name, pattern, color) in sorted(seen.items()):
            out.append(LegendEntry("lg_context", f"bg_{bid}", name, _pattern_sample(pattern, color)))
    if "household" in view._drawn_kinds:
        out.append(LegendEntry("lg_context", "household", t("lg_household"), _household_sample))
    return out


LEGEND_SECTIONS.append(_family_context)

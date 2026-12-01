"""Birth events, twins, backgrounds and households in the shared view."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGraphicsPathItem

from app.services.family_context_service import BirthEventInfo, HouseholdInfo
from app.services.family_tree_service import FamilyTreeGraph, FamilyTreeNode
from app.ui.widgets.family_tree.render_options import TreeRenderOptions
from app.ui.widgets.family_tree_view import FamilyTreeView

F, M, C1, C2, X, T1, T2 = 1, 2, 3, 4, 5, 6, 7


def _ev(i, outcome, date=None, person=None):
    return BirthEventInfo(i, M, F, outcome, date, None, None, person, None)


def _graph(**extra) -> FamilyTreeGraph:
    g = FamilyTreeGraph(root_id=F)
    kids = (C1, C2)
    g.nodes[F] = FamilyTreeNode(F, "F", 0, (), kids, (M,), gender="male")
    g.nodes[M] = FamilyTreeNode(M, "M", 0, (), kids, (F,), gender="female")
    g.nodes[C1] = FamilyTreeNode(C1, "C1", 1, (F, M), (), (), birth_date="1955")
    g.nodes[C2] = FamilyTreeNode(C2, "C2", 1, (F, M), (), (), birth_date="1962")
    for k, v in extra.items():
        setattr(g, k, v)
    return g


def _view(qtbot, g, **opts):
    v = FamilyTreeView()
    qtbot.addWidget(v)
    v.set_graph(g, focus_id=F, options=TreeRenderOptions(**opts))
    return v


def _x(v, pid):
    return v._node_items[pid].x()


def test_event_between_siblings_and_rows_unchanged(qtbot):
    plain = _view(qtbot, _graph(events=[_ev(9, "miscarriage", "1958")]))
    assert plain._event_items == []  # hidden by default
    v = _view(qtbot, _graph(events=[_ev(9, "miscarriage", "1958")]), show_birth_events=True)
    ev_x = v._graph.nodes[-9] and next(it for it in v._event_items).sceneBoundingRect().center().x()
    assert v._node_items[C1].sceneBoundingRect().center().x() < ev_x < \
        v._node_items[C2].sceneBoundingRect().center().x()
    assert v._row_h == plain._row_h
    assert -9 not in v._node_items  # never a selectable person


def test_each_outcome_draws_a_mark(qtbot):
    for outcome in ("pregnancy", "miscarriage", "abortion", "stillbirth"):
        v = _view(qtbot, _graph(events=[_ev(9, outcome, "1958")]), show_birth_events=True,
                  style="genogram")
        assert v._event_items and f"event:{outcome}" in v._drawn_kinds


def test_linked_stillbirth_half_size(qtbot):
    v = _view(qtbot, _graph(events=[_ev(9, "stillbirth", person=C2)]), show_birth_events=True,
              style="genogram")
    assert v._rect_items[C2].scale() == 0.5
    assert -9 not in v._graph.nodes


def _twin_graph(kind):
    g = FamilyTreeGraph(root_id=F)
    kids = (C1, T1, X, T2)
    g.nodes[F] = FamilyTreeNode(F, "F", 0, (), kids, (M,), gender="male")
    g.nodes[M] = FamilyTreeNode(M, "M", 0, (), kids, (F,), gender="female")
    for pid, date in ((C1, "1950"), (T1, "1955"), (X, "1960"), (T2, "1965")):
        g.nodes[pid] = FamilyTreeNode(pid, str(pid), 1, (F, M), (), (), birth_date=date)
    g.twins = {T1: (1, kind), T2: (1, kind)}
    return g


def test_twins_adjacent_and_identical_bar(qtbot):
    v = _view(qtbot, _twin_graph("identical"))
    order = sorted((C1, T1, X, T2), key=lambda p: _x(v, p))
    assert abs(order.index(T1) - order.index(T2)) == 1
    assert len(v._twin_items) == 1  # identical bar
    fr = _view(qtbot, _twin_graph("fraternal"))
    assert fr._twin_items == []
    off = _view(qtbot, _twin_graph("identical"), show_twins=False)
    assert off._twin_items == []


def test_background_stripes_under_health(qtbot):
    bgs = {C1: ((1, "A", "waves", "#2e9e4f"), (2, "B", "grid", "#888888"))}
    cond = {C1: (("cardiac", "#e53935", "illness", "active"),)}
    v = _view(qtbot, _graph(backgrounds=bgs, conditions=cond), style="genogram",
              show_backgrounds=True, show_health=True)
    kids = v._node_items[C1].childItems()
    pats = [c for c in kids if isinstance(c, QGraphicsPathItem)
            and c.brush().style() not in (Qt.NoBrush, Qt.SolidPattern)]
    assert len(pats) == 2
    health = [c for c in kids if isinstance(c, QGraphicsPathItem)
              and c.brush().color().name() == "#e53935"]
    assert kids.index(pats[-1]) < kids.index(health[0])
    assert v._drawn_backgrounds == {1, 2}


def test_households_frame_and_year(qtbot):
    hh = HouseholdInfo(1, "H", None, "1950", None, "#1f77b4", None,
                       ((F, None, None), (M, None, None), (C1, "1955", "1970")))
    v = _view(qtbot, _graph(households=[hh]), show_households=True)
    (item,) = v._household_items
    # F, M and C1: a frame would also enclose C2 -> dashed connector instead.
    assert item.pen().style() == Qt.DashLine
    y75 = _view(qtbot, _graph(households=[hh]), show_households=True, at_year=1975)
    (frame,) = y75._household_items
    assert frame.pen().style() == Qt.SolidLine
    rect = frame.sceneBoundingRect()
    assert rect.contains(y75._node_items[F].sceneBoundingRect())
    assert not rect.intersects(y75._node_items[C1].sceneBoundingRect())
    assert _view(qtbot, _graph(households=[hh]))._household_items == []


def test_legend_names_background_and_events(qtbot):
    from app.ui.widgets.family_tree.legend import collect_legend

    bgs = {C1: ((7, "Székely", "waves", "#2e9e4f"),)}
    v = _view(qtbot, _graph(backgrounds=bgs, events=[_ev(9, "miscarriage", "1958")]),
              style="genogram", show_backgrounds=True, show_birth_events=True)
    ctx = {e.key: e.label for e in collect_legend(v) if e.section == "lg_context"}
    assert ctx.get("bg_7") == "Székely" and "event_miscarriage" in ctx
    tw = _view(qtbot, _twin_graph("identical"))
    assert "twins_identical" in {e.key for e in collect_legend(tw)}


def test_birth_events_not_exported_by_default(qtbot, tmp_path):
    from app.ui.widgets.family_tree.scene_export import export_scene

    v = _view(qtbot, _graph(events=[_ev(9, "pregnancy", "1958")]), show_birth_events=True)
    shown = len(v._event_items)
    assert shown
    export_scene(v, tmp_path / "a.svg")
    assert len(v._event_items) == shown  # screen restored after the export redraw
    assert -9 in v._graph.nodes and len([n for n in v._graph.nodes if n < 0]) == 1
    out = export_scene(v, tmp_path / "b.svg", include_birth_events=True)
    without = (tmp_path / "a.svg").read_text(encoding="utf-8").count("<path")
    assert out.read_text(encoding="utf-8").count("<path") > without

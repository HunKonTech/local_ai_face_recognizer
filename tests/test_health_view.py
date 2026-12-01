"""Health fills and dots in the shared view (add-genogram-health-markings)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsPathItem

from app.services.family_tree_service import FamilyTreeGraph, FamilyTreeNode
from app.ui.widgets.family_tree.render_options import TreeRenderOptions
from app.ui.widgets.family_tree_view import FamilyTreeView

A, B = 1, 2
CARDIAC = ("cardiac", "#e53935", "illness", "active")
ALCOHOL = ("alcohol", "#8b4513", "substance", "active")
DEPR_SUSP = ("depression", "#5c6bc0", "illness", "suspected")


def _graph(conditions) -> FamilyTreeGraph:
    g = FamilyTreeGraph(root_id=A)
    g.nodes[A] = FamilyTreeNode(A, "A", 0, (), (), (B,), gender="male")
    g.nodes[B] = FamilyTreeNode(B, "B", 0, (), (), (A,), gender="female")
    g.conditions = conditions
    return g


def _view(qtbot, g, **opts):
    v = FamilyTreeView()
    qtbot.addWidget(v)
    v.set_graph(g, focus_id=A, options=TreeRenderOptions(**opts))
    return v


def _fills(v, pid):
    return [
        c for c in v._node_items[pid].childItems()
        if isinstance(c, QGraphicsPathItem) and c.brush().style() != Qt.NoBrush
        and c.brush().color().name() != "#ffffff"
    ]


def test_hidden_by_default(qtbot):
    v = _view(qtbot, _graph({A: (CARDIAC,)}), style="genogram")
    assert _fills(v, A) == []


def test_classic_illness_and_substance(qtbot):
    v = _view(qtbot, _graph({A: (CARDIAC, ALCOHOL)}), style="genogram", show_health=True)
    colors = sorted(f.brush().color().name() for f in _fills(v, A))
    assert colors == ["#8b4513", "#e53935"]
    assert v._drawn_health == {"cardiac", "alcohol"}


def test_suspected_is_hatched(qtbot):
    v = _view(qtbot, _graph({A: (DEPR_SUSP,)}), style="genogram", show_health=True)
    (fill,) = _fills(v, A)
    assert fill.brush().style() == Qt.BDiagPattern


def test_quadrants_three(qtbot):
    marks = (CARDIAC, ALCOHOL, DEPR_SUSP)
    v = _view(qtbot, _graph({A: marks}), style="genogram", show_health=True,
              health_style="quadrants")
    assert len(_fills(v, A)) == 3


def test_outline_on_top_of_fill(qtbot):
    v = _view(qtbot, _graph({A: (CARDIAC,)}), style="genogram", show_health=True)
    children = v._node_items[A].childItems()
    assert children.index(v._rect_items[A]) > children.index(_fills(v, A)[0])


def test_boxes_dots(qtbot):
    v = _view(qtbot, _graph({A: (CARDIAC, ALCOHOL)}), show_health=True)
    dots = [c for c in v._node_items[A].childItems() if isinstance(c, QGraphicsEllipseItem)
            and c.rect().width() == v.HEALTH_DOT]
    assert len(dots) == 2

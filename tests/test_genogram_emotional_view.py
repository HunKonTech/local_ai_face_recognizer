"""Emotional overlay lines and acquaintance tooltips in the shared view."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QGraphicsPathItem

from app.db.genogram_models import EMOTIONAL_TYPES
from app.services.emotional_link_service import EmotionalLinkInfo
from app.services.family_tree_service import FamilyTreeGraph, FamilyTreeNode
from app.ui import i18n
from app.ui.i18n import t
from app.ui.widgets.family_tree.emotional_styles import EMOTIONAL_LINES, preview_pixmap
from app.ui.widgets.family_tree.render_options import TreeRenderOptions
from app.ui.widgets.family_tree_view import FamilyTreeView

A, B, C = 1, 2, 3


@pytest.fixture(autouse=True)
def _no_prefs_write(monkeypatch):
    """Language switches in these tests must never touch the user's prefs file."""
    monkeypatch.setattr(i18n, "_save_prefs", lambda: None)
    old = i18n.current_language()
    yield
    i18n._lang = old


def set_language(lang):
    i18n.set_language(lang)


def _link(i, a, b, code, start=None, end=None):
    return EmotionalLinkInfo(i, a, b, code, start, end, None)


def _graph(emotional) -> FamilyTreeGraph:
    g = FamilyTreeGraph(root_id=A)
    g.nodes[A] = FamilyTreeNode(A, "A", 0, (), (C,), (B,), gender="male")
    g.nodes[B] = FamilyTreeNode(B, "B", 0, (), (C,), (A,), gender="female")
    g.nodes[C] = FamilyTreeNode(C, "C", 1, (A, B), (), ())
    g.emotional = emotional
    return g


def _view(qtbot, graph, **opts):
    v = FamilyTreeView()
    qtbot.addWidget(v)
    v.set_graph(graph, focus_id=A, options=TreeRenderOptions(**opts))
    return v


def test_catalog_has_spec_group_and_strings():
    assert set(EMOTIONAL_LINES) == set(EMOTIONAL_TYPES)
    for lang in ("en", "hu"):
        set_language(lang)
        for code, (group, _d) in EMOTIONAL_TYPES.items():
            assert t(f"et_{code}") != f"et_{code}"
            assert t(f"eg_{group}") != f"eg_{group}"
    set_language("en")


def test_off_by_default(qtbot):
    v = _view(qtbot, _graph([_link(1, A, B, "conflict")]))
    assert v._emotional_items == []


def test_conflict_in_genogram_and_close_in_boxes(qtbot):
    geno = _view(qtbot, _graph([_link(1, A, B, "conflict")]), style="genogram", emotional_mode="all")
    assert len(geno._emotional_items) == 2  # double dashed red
    boxes = _view(qtbot, _graph([_link(1, A, C, "close")]), emotional_mode="all")
    assert len(boxes._emotional_items) == 2
    # Layout unchanged by emotional lines.
    plain = _view(qtbot, _graph([]))
    assert boxes._node_items[C].pos() == plain._node_items[C].pos()


def test_controlling_has_arrow_at_b(qtbot):
    v = _view(qtbot, _graph([_link(1, B, C, "controlling")]), emotional_mode="all")
    paths = [i for i in v._emotional_items if isinstance(i, QGraphicsPathItem)]
    c_center = v._node_items[C].sceneBoundingRect().center()
    b_center = v._node_items[B].sceneBoundingRect().center()
    heads = [p for p in paths if p.path().elementCount() == 3]  # open arrow: 3 points
    assert heads
    tip = heads[0].sceneBoundingRect().center()
    assert (tip - c_center).manhattanLength() < (tip - b_center).manhattanLength()


def test_two_links_of_a_pair_are_separate_and_year_filter(qtbot):
    links = [_link(1, A, B, "close", "1990", "2000"), _link(2, A, B, "cutoff", "2000")]
    both = _view(qtbot, _graph(links), emotional_mode="all")
    assert len(both._emotional_items) == 2 + 1 + 2  # close x2, cutoff line + 2 bars
    year = _view(qtbot, _graph(links), emotional_mode="all", at_year=1995)
    assert len(year._emotional_items) == 2


def test_hidden_person_link_not_drawn(qtbot):
    g = _graph([_link(1, A, 99, "hostile")])
    v = _view(qtbot, g, emotional_mode="all")
    assert v._emotional_items == []


def test_filter_by_group(qtbot):
    links = [_link(1, A, B, "harmony"), _link(2, A, C, "hostile")]
    v = _view(qtbot, _graph(links), emotional_mode="filter",
              emotional_filter=frozenset({"positive"}))
    assert len(v._emotional_items) == 1


def test_preview_pixmap(qtbot):
    pix = preview_pixmap("controlling")
    assert pix.width() == 64 and not pix.isNull()


def test_acquaintance_tooltip(qtbot):
    from dataclasses import replace

    g = _graph([])
    g.nodes[50] = replace(FamilyTreeNode(50, "F", 0))
    g.satellites = {50: A}
    g.friend_edges = [(50, A)]
    g.acquaintances = {(A, 50): [("classmate", "1980", "1984")]}
    g.context_names = {"classmate": ("Classmate", "Osztálytárs")}
    set_language("en")
    v = _view(qtbot, g)
    assert v._friend_items[0].toolTip() == "Classmate (1980–1984)"

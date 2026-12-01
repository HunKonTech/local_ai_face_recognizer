"""Legend content, export options and the on-screen overlay."""

from __future__ import annotations

import pytest

from app.db.database import init_db
from app.services.family_tree_service import FamilyTreeGraph, FamilyTreeNode
from app.ui.i18n import t
from app.ui.widgets.family_tree.legend import collect_legend
from app.ui.widgets.family_tree.render_options import TreeRenderOptions
from app.ui.widgets.family_tree.scene_export import export_scene
from app.ui.widgets.family_tree_view import FamilyTreeView

A, B, C, D = 1, 2, 3, 4
CARDIAC = ("cardiac", "#e53935", "illness", "active")


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "lg.db")


def _graph() -> FamilyTreeGraph:
    g = FamilyTreeGraph(root_id=A)
    g.nodes[A] = FamilyTreeNode(A, "A", 0, (), (C,), (B, D), gender="male")
    g.nodes[B] = FamilyTreeNode(B, "B", 0, (), (C,), (A,), gender="female")
    g.nodes[D] = FamilyTreeNode(D, "D", 0, (), (), (A,), gender="female")
    g.nodes[C] = FamilyTreeNode(C, "C", 1, (A, B), (), ())
    g.couple_status = {(A, D): "divorced"}
    g.conditions = {A: (CARDIAC,)}
    return g


def _view(qtbot, **opts):
    v = FamilyTreeView()
    qtbot.addWidget(v)
    v.set_graph(_graph(), focus_id=A, options=TreeRenderOptions(**opts))
    return v


def test_only_used_line_entries(db, qtbot):
    v = _view(qtbot)
    entries = collect_legend(v)
    couples = {e.key for e in entries if e.section == "lg_couples"}
    parents = {e.key for e in entries if e.section == "lg_parents"}
    assert couples == {"married", "divorced"}
    assert parents == {"biological"}
    assert not [e for e in entries if e.section == "lg_health"]


def test_health_entry_when_drawn(db, qtbot):
    v = _view(qtbot, style="genogram", show_health=True)
    assert [e.key for e in collect_legend(v) if e.section == "lg_health"] == ["cardiac"]


def test_overlay_toggle_follows_style_and_not_exported(db, qtbot, tmp_path):
    v = _view(qtbot, show_legend=True)
    v.resize(800, 600)
    assert v._legend_overlay is not None and v._legend_overlay.isVisibleTo(v)
    n_boxes = v._legend_overlay.entry_count
    v.set_graph(_graph(), focus_id=A,
                options=TreeRenderOptions(style="genogram", show_legend=True))
    assert v._legend_overlay.entry_count >= n_boxes
    svg = export_scene(v, tmp_path / "x.svg").read_text(encoding="utf-8")
    assert t("legend_title") not in svg
    hidden = _view(qtbot)
    assert hidden._legend_overlay is None


def test_export_health_option_and_legend(db, qtbot, tmp_path):
    v = _view(qtbot, style="genogram", show_health=True)
    before = len(v._drawn_health)
    out = export_scene(v, tmp_path / "nohealth.svg")
    assert "#e53935" not in out.read_text(encoding="utf-8").lower()
    assert len(v._drawn_health) == before == 1  # screen restored
    out2 = export_scene(v, tmp_path / "health.svg", include_health=True, legend=True)
    svg = out2.read_text(encoding="utf-8").lower()
    assert "#e53935" in svg
    assert t("legend_title").lower() in svg

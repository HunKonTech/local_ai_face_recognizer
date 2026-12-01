"""Genogram rendering in the shared FamilyTreeView (add-genogram-style)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsRectItem, QGraphicsSimpleTextItem

from app.services.family_tree_service import FamilyTreeGraph, FamilyTreeNode, PetNode
from app.ui.widgets.family_tree.line_styles import COUPLE_LINES, PARENT_LINES
from app.ui.widgets.family_tree.node_symbol import age_at_death, symbol_kind
from app.ui.widgets.family_tree.render_options import TreeRenderOptions
from app.ui.widgets.family_tree_view import FamilyTreeView

# P (1, male) == M (2, female); child C (3, nonbinary identity, deceased w/o date);
# P's second partner S2 (4, unknown gender, died aged 74).
P, M, C, S2 = 1, 2, 3, 4


def _graph(**extra) -> FamilyTreeGraph:
    g = FamilyTreeGraph(root_id=P)
    g.nodes[P] = FamilyTreeNode(P, "Apa Péter", 0, (), (C,), (M, S2), gender="male")
    g.nodes[M] = FamilyTreeNode(M, "Anya", 0, (), (C,), (P,), gender="female")
    g.nodes[C] = FamilyTreeNode(
        C, "Gyerek", 1, (P, M), (), (), gender="male",
        gender_identity="nonbinary", is_deceased=True,
    )
    g.nodes[S2] = FamilyTreeNode(
        S2, "Második", 0, (), (), (P,), birth_date="1920", death_date="1994", is_deceased=True,
    )
    for k, v in extra.items():
        setattr(g, k, v)
    return g


def _view(qtbot, graph, **opts) -> FamilyTreeView:
    view = FamilyTreeView()
    qtbot.addWidget(view)
    view.set_graph(graph, focus_id=graph.root_id, options=TreeRenderOptions(**opts))
    return view


def _texts(view, pid) -> list[str]:
    return [
        c.text() for c in view._node_items[pid].childItems()
        if isinstance(c, QGraphicsSimpleTextItem)
    ]


# --- helpers --------------------------------------------------------------

def test_catalog_complete():
    from app.db.models import COUPLE_STATUSES, PARENT_KINDS

    assert set(COUPLE_LINES) == set(COUPLE_STATUSES)
    assert set(PARENT_LINES) == set(PARENT_KINDS)


def test_symbol_kind_and_age():
    node = FamilyTreeNode(1, "x", 0, gender="male", gender_identity="trans_female")
    assert symbol_kind(node, False) == "male"
    assert symbol_kind(node, True) == "trans_female"
    assert symbol_kind(FamilyTreeNode(2, "y", 0), False) == "unknown"
    assert age_at_death("1920.03.01", "1994") == 74
    assert age_at_death(None, "1994") is None


# --- line styles ----------------------------------------------------------

def test_divorced_line_has_two_slashes(qtbot):
    view = _view(qtbot, _graph(couple_status={(P, M): "divorced"}))
    assert len(view._decor_items) == 2
    spouse = [it for it in view._connector_items if it["kind"] == "spouse"]
    assert {it["spec"] for it in spouse} == {COUPLE_LINES["divorced"], COUPLE_LINES["married"]}


def test_line_style_survives_selection_recolour(qtbot):
    view = _view(qtbot, _graph(couple_status={(P, M): "engaged"}))
    view.set_selected(P)
    item = next(it for it in view._connector_items
                if it["kind"] == "spouse" and it["pair"] == frozenset((P, M)))
    assert item["item"].pen().style() == Qt.CustomDashLine


def test_foster_child_dotted_and_mixed_kinds_split(qtbot):
    view = _view(qtbot, _graph(parent_kind={(P, C): "foster", (M, C): "foster"}))
    drops = [it for it in view._connector_items if it.get("role") == "childdrop"]
    assert len(drops) == 1 and drops[0]["item"].pen().style() == Qt.CustomDashLine
    view = _view(qtbot, _graph(parent_kind={(P, C): "step"}))
    drops = [it for it in view._connector_items if it.get("role") == "childdrop"]
    assert len(drops) == 2  # step father + biological mother side by side


def test_line_styles_also_in_boxes(qtbot):
    view = _view(qtbot, _graph(parent_kind={(P, C): "adopted", (M, C): "adopted"}))
    assert not view.render_options().is_genogram
    assert view._decor_items  # adopted companion line


# --- symbols --------------------------------------------------------------

def test_genogram_symbols_and_rows(qtbot):
    view = _view(qtbot, _graph(), style="genogram")
    shapes = view._rect_items
    assert isinstance(shapes[P], QGraphicsPathItem)
    # Square for male, circle for female differ in element count/shape.
    assert shapes[P].path().elementCount() != shapes[M].path().elementCount()
    # Same row: same y; label block below the symbol.
    assert view._node_items[P].y() == view._node_items[M].y() == view._node_items[S2].y()
    assert "Apa Péter" in _texts(view, P)
    # Age at death written inside S2's symbol.
    assert "74" in _texts(view, S2)
    # No photos in genogram style.
    assert not view._pending_photos


def test_identity_shape_only_when_enabled(qtbot):
    off = _view(qtbot, _graph(), style="genogram")
    on = _view(qtbot, _graph(), style="genogram", show_gender_identity=True)
    assert off._rect_items[C].path().elementCount() != on._rect_items[C].path().elementCount()


def test_index_marker_default_root_and_chosen(qtbot):
    view = _view(qtbot, _graph(), style="genogram")
    assert view._index_id == P and view._index_item is not None
    view = _view(qtbot, _graph(), index_person_id=M)
    assert view._index_id == M and isinstance(view._index_item, QGraphicsRectItem)
    view = _view(qtbot, _graph(), index_person_id=999)
    assert view._index_id == P


def test_boxes_deceased_cross(qtbot):
    view = _view(qtbot, _graph())
    assert len(view._marker_items) == 2  # C and S2


# --- pets -----------------------------------------------------------------

def _pets():
    dog = PetNode(10, "Dsin", owner_ids=(P,))
    cat = PetNode(11, "Cica", death_date="2020", owner_ids=(P, M))
    return {P: (dog, cat), M: (cat,)}


def test_pets_hidden_by_default(qtbot):
    view = _view(qtbot, _graph(pets=_pets()))
    assert not view._pet_items


def test_pets_drawn_once_with_lines_to_owners(qtbot):
    base = _view(qtbot, _graph(), style="genogram")
    view = _view(qtbot, _graph(pets=_pets()), style="genogram", show_pets=True)
    labels = [i.text() for i in view._pet_items if isinstance(i, QGraphicsSimpleTextItem)]
    assert sorted(labels) == ["Cica", "Dsin"]
    assert list(view._hosts) == [P]
    lines = [i for i in view._pet_items if isinstance(i, QGraphicsPathItem)
             and i.pen().style() == Qt.DotLine and i.zValue() < 0]
    assert len(lines) == 3  # dog->P, cat->P, cat->M
    # Generations unchanged: same rows, the owners' row only gets taller.
    assert view._node_items[P].y() == view._node_items[M].y() == base._node_items[P].y()
    assert view._node_items[C].y() > base._node_items[C].y()


# --- export ---------------------------------------------------------------

def test_genogram_svg_export_has_vector_marks(qtbot, tmp_path):
    from app.ui.widgets.family_tree.scene_export import export_scene

    view = _view(qtbot, _graph(couple_status={(P, M): "divorced"}), style="genogram")
    out = export_scene(view, tmp_path / "geno.svg")
    svg = out.read_text(encoding="utf-8")
    assert svg.count("<path") >= 6
    assert "Apa" in svg
    png = export_scene(view, tmp_path / "geno.png", scale=1.0)
    assert png.stat().st_size > 0


def test_friends_float_without_moving_family(qtbot):
    from dataclasses import replace

    friend = FamilyTreeNode(50, "Barát", 0)
    off = _view(qtbot, _graph())
    g = _graph()
    g.nodes[50] = replace(friend)
    g.satellites = {50: P}
    g.friend_edges = [(50, P)]
    on = _view(qtbot, g)
    for pid in (P, M, C, S2):
        assert on._node_items[pid].pos() == off._node_items[pid].pos()
    fr = on._node_items[50].sceneBoundingRect()
    for pid in (P, M, C, S2):
        assert not fr.intersects(on._node_items[pid].sceneBoundingRect())
    assert on.scene().sceneRect().contains(fr)

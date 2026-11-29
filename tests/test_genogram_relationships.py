"""Couple status, parent kind and marriage order storage (add-genogram-style)."""

from __future__ import annotations

import pytest

from app.db.database import init_db, session_scope
from app.db.models import Person, Relationship
from app.services.family_service import FamilyService


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "gr.db")


def _p(name, **kw) -> int:
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_status_kind_round_trip_and_clear(db):
    a, b, c = _p("A"), _p("B"), _p("C")
    with session_scope() as s:
        svc = FamilyService(s)
        svc.add_spouse(b, a)
        svc.add_parent_child(a, c)
        svc.set_couple_status(b, a, "divorced")
        svc.set_parent_kind(a, c, "adopted")
        s.commit()
    with session_scope() as s:
        rels = {r.relationship_type: r for r in s.query(Relationship)}
        assert rels["Spouse"].couple_status == "divorced"
        assert rels["ParentChild"].parent_kind == "adopted"
        svc = FamilyService(s)
        svc.set_couple_status(a, b, None)
        svc.set_parent_kind(a, c, "bogus")
        s.commit()
    with session_scope() as s:
        rels = {r.relationship_type: r for r in s.query(Relationship)}
        assert rels["Spouse"].couple_status is None
        assert rels["ParentChild"].parent_kind is None


def test_marriage_order_stored_on_correct_side(db):
    anna, bela, other = _p("Anna"), _p("Bela"), _p("Other")
    with session_scope() as s:
        svc = FamilyService(s)
        svc.add_spouse(anna, bela, start_date="1955")
        svc.add_spouse(anna, other, start_date="1940")
        svc.set_marriage_order(bela, anna, 1)
        s.commit()
    with session_scope() as s:
        svc = FamilyService(s)
        rel = svc._spouse_rel(anna, bela)
        assert (rel.order_a, rel.order_b) == (None, 1)  # anna has the lower id
        info_anna = svc.marriage_order_info(anna)
        assert info_anna[bela].order == 2 and not info_anna[bela].is_manual
        assert info_anna[other].order == 1
        assert svc.marriage_order_info(bela)[anna].is_manual
        svc.set_marriage_order(bela, anna, None)
        s.commit()
    with session_scope() as s:
        assert FamilyService(s)._spouse_rel(anna, bela).order_b is None


def test_order_from_family_code(db):
    p = _p("P", family_code="G1")
    s1 = _p("S1", family_code="G1H2")
    s2 = _p("S2", family_code="G1H1")
    with session_scope() as s:
        svc = FamilyService(s)
        svc.add_spouse(p, s1)
        svc.add_spouse(p, s2)
        s.commit()
    with session_scope() as s:
        info = FamilyService(s).marriage_order_info(p)
        assert info[s2].order == 1 and info[s1].order == 2


# --- Editor UI ------------------------------------------------------------

def test_couple_dialog_fill_and_clear(qtbot):
    from app.ui.dialogs.relationship_details_dialogs import CoupleDetailsDialog

    dlg = CoupleDetailsDialog("Anna", "Bela", "1955", None, None, "engaged", (None, 2), (3, 1))
    qtbot.addWidget(dlg)
    assert dlg.couple_status() == "engaged"
    assert dlg.subject_order() is None
    assert dlg._subject_order.fill_btn.isEnabled()
    dlg._subject_order.fill_btn.click()
    assert dlg.subject_order() == 2
    assert dlg.spouse_order() == 3
    dlg._spouse_order.spin.setValue(0)
    assert dlg.spouse_order() is None


def test_editor_saves_couple_details(db, qtbot, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from app.ui.dialogs import relationship_details_dialogs as rdd
    from app.ui.dialogs.family_tree_editor_dialog import FamilyTreeEditorDialog

    anna, bela = _p("Anna"), _p("Bela")
    with session_scope() as s:
        FamilyService(s).add_spouse(anna, bela, start_date="1955")
        s.commit()

    def fake_exec(self):
        self._status.setCurrentIndex(self._status.findData("divorced"))
        self._subject_order._fill()
        return QDialog.Accepted

    monkeypatch.setattr(rdd.CoupleDetailsDialog, "exec", fake_exec)
    ed = FamilyTreeEditorDialog(anna)
    qtbot.addWidget(ed)
    item = None
    from app.ui.dialogs.family_tree_editor_dialog import _ROLE_DATA, REL_SPOUSE_ROW

    for i in range(ed._rel_list.count()):
        it = ed._rel_list.item(i)
        if (it.data(_ROLE_DATA) or (None,))[0] == REL_SPOUSE_ROW:
            item = it
    ed._on_edit_marriage(item)
    with session_scope() as s:
        rel = FamilyService(s)._spouse_rel(anna, bela)
        assert rel.couple_status == "divorced"
        assert rel.order_a == 1  # Anna (lower id) stored her derived order


def test_editor_saves_parent_kind(db, qtbot, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from app.ui.dialogs import relationship_details_dialogs as rdd
    from app.ui.dialogs.family_tree_editor_dialog import (
        _ROLE_DATA,
        REL_PARENT_CHILD_PARENT,
        FamilyTreeEditorDialog,
    )

    parent, child = _p("P"), _p("C")
    with session_scope() as s:
        FamilyService(s).add_parent_child(parent, child)
        s.commit()

    def fake_exec(self):
        self._kind.setCurrentIndex(self._kind.findData("foster"))
        return QDialog.Accepted

    monkeypatch.setattr(rdd.ParentKindDialog, "exec", fake_exec)
    ed = FamilyTreeEditorDialog(child)
    qtbot.addWidget(ed)
    for i in range(ed._rel_list.count()):
        it = ed._rel_list.item(i)
        if (it.data(_ROLE_DATA) or (None,))[0] == REL_PARENT_CHILD_PARENT:
            ed._on_edit_marriage(it)
    with session_scope() as s:
        assert FamilyService(s)._parent_rel(parent, child).parent_kind == "foster"


# --- Graph data -----------------------------------------------------------

def test_graph_carries_genogram_data(db):
    from app.db.models import ObjectPersonLink, Pet, TaggedObject
    from app.services.family_tree_service import FamilyTreeService
    from app.services.tree_view_service import filter_graph

    p = _p("P", is_deceased=True, gender_identity="nonbinary")
    s1, s2, c = _p("S1", death_date="2000"), _p("S2"), _p("C")
    with session_scope() as s:
        svc = FamilyService(s)
        svc.add_spouse(p, s1, start_date="1970")
        svc.add_spouse(p, s2, start_date="1950")
        svc.set_couple_status(p, s2, "divorced")
        svc.add_parent_child(p, c)
        svc.set_parent_kind(p, c, "adopted")
        obj = TaggedObject(name="Dsin")
        s.add(obj)
        s.flush()
        s.add(Pet(object_id=obj.id, species="dog"))
        s.add(ObjectPersonLink(object_id=obj.id, person_id=p, role="owner"))
        s.add(ObjectPersonLink(object_id=obj.id, person_id=s1, role="creator"))
        s.commit()
    with session_scope() as s:
        tree = FamilyTreeService(s)
        graph = tree.build_tree(p)
        assert graph.node(p).is_deceased and graph.node(p).gender_identity == "nonbinary"
        assert graph.node(s1).is_deceased and not graph.node(s2).is_deceased
        assert graph.couple_status[tuple(sorted((p, s2)))] == "divorced"
        assert graph.parent_kind[(p, c)] == "adopted"
        assert graph.spouse_order[p] == (s2, s1)
        assert graph.pets == {}
        tree.attach_pets(graph)
        assert [pet.name for pet in graph.pets[p]] == ["Dsin"]
        assert s1 not in graph.pets
        shown = filter_graph(graph, {p, s1, c})
        assert shown.spouse_order[p] == (s1,)
        assert shown.parent_kind[(p, c)] == "adopted"

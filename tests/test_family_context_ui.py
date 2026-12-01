"""Editors for birth events, twins, backgrounds and households."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.family_context_service import (
    BackgroundService,
    BirthEventService,
    HouseholdService,
    TwinService,
)
from app.services.family_service import FamilyService
from app.ui.dialogs import family_context_dialogs as fcd
from app.ui.i18n import t


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "fcu.db")


def _p(name, **kw):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_abortion_for_couple_and_editor_list(db, qtbot):
    from app.ui.dialogs.family_tree_editor_dialog import FamilyTreeEditorDialog

    f, m = _p("F", gender="male"), _p("M", gender="female")
    with session_scope() as s:
        FamilyService(s).add_spouse(f, m)
        s.commit()
    dlg = fcd.BirthEventDialog(mother=m, father=f)
    qtbot.addWidget(dlg)
    dlg.outcome.setCurrentIndex(dlg.outcome.findData("abortion"))
    dlg.date.setText("1961")
    dlg.accept()
    with session_scope() as s:
        (e,) = BirthEventService(s).for_person(m)
    assert (e.outcome, e.mother_id, e.father_id, e.event_date) == ("abortion", m, f, "1961")
    ed = FamilyTreeEditorDialog(f)
    qtbot.addWidget(ed)
    texts = [ed._rel_list.item(i).text() for i in range(ed._rel_list.count())]
    assert any(t("po_abortion") in x for x in texts)


def test_twin_suggestion_stores_nothing_until_accepted(db, qtbot):
    from app.ui.dialogs.family_tree_editor_dialog import FamilyTreeEditorDialog

    p = _p("P")
    a, b = _p("A", birth_date="1950.03.12"), _p("B", birth_date="1950.03.12")
    with session_scope() as s:
        FamilyService(s).add_parent_child(p, a)
        FamilyService(s).add_parent_child(p, b)
        s.commit()
    ed = FamilyTreeEditorDialog(a)
    qtbot.addWidget(ed)
    assert not ed._twin_banner.isHidden()
    with session_scope() as s:
        assert TwinService(s).set_of(a) is None
    ed._accept_twin_suggestion()
    with session_scope() as s:
        assert TwinService(s).set_of(a).members == (a, b)
    assert ed._twin_banner.isHidden()


def test_twins_dialog_saves_kind(db, qtbot):
    p, a, b = _p("P"), _p("A"), _p("B")
    with session_scope() as s:
        FamilyService(s).add_parent_child(p, a)
        FamilyService(s).add_parent_child(p, b)
        s.commit()
    dlg = fcd.TwinsDialog(a)
    qtbot.addWidget(dlg)
    dlg.members.item(0).setCheckState(Qt.Checked)
    dlg.kind.setCurrentIndex(dlg.kind.findData("identical"))
    dlg.accept()
    with session_scope() as s:
        assert TwinService(s).set_of(b).kind == "identical"


def test_two_backgrounds_in_order(db, qtbot):
    from app.ui.dialogs.person_info_dialog import PersonInfoDialog, save_person_dialog

    pid = _p("A")
    with session_scope() as s:
        sv = BackgroundService(s).save(None, "Sváb", "grid", "#888888")
        sz = BackgroundService(s).save(None, "Székely", "waves", "#2e9e4f")
        s.commit()
    with session_scope() as s:
        dlg = PersonInfoDialog(s.get(Person, pid))
    qtbot.addWidget(dlg)
    lst = dlg._backgrounds.list
    for i in range(lst.count()):
        lst.item(i).setCheckState(Qt.Checked)
    # Move "Székely" to the top (drag-reorder equivalent).
    row = next(i for i in range(lst.count()) if lst.item(i).data(Qt.UserRole) == sz.id)
    lst.insertItem(0, lst.takeItem(row))
    with session_scope() as s:
        save_person_dialog(pid, dlg, s)
    with session_scope() as s:
        assert BackgroundService(s).person_backgrounds(pid) == [sz.id, sv.id]


def test_background_catalog_dialog(db, qtbot, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    dlg = fcd.BackgroundCatalogDialog()
    qtbot.addWidget(dlg)
    dlg.name.setText("Székely")
    dlg.pattern.setCurrentIndex(dlg.pattern.findData("waves"))
    dlg._add()
    dlg._add()  # duplicate name
    assert len(dlg._items) == 1 and warnings


def test_household_with_three_members(db, qtbot, monkeypatch):
    p, m, c = _p("P"), _p("M"), _p("C")
    dlg = fcd.HouseholdDialog(p)
    qtbot.addWidget(dlg)
    dlg.name.setText("Kiss család")
    dlg._add_member_row(m, "M")
    dlg._add_member_row(c, "C", "1952", "1970")
    dlg.accept()
    with session_scope() as s:
        (hh,) = HouseholdService(s).for_person(c)
    assert hh.name == "Kiss család" and {x[0] for x in hh.members} == {p, m, c}
    lst = fcd.HouseholdsDialog(p)
    qtbot.addWidget(lst)
    assert lst.list.count() == 1


def test_household_menu_entries(db, qtbot):
    from app.tree_studio.window import TreeStudioWindow

    pid = _p("Solo", external_family_code="#S#")
    w = TreeStudioWindow()
    qtbot.addWidget(w)
    w.new_view("#S#")
    texts = [a.text() for a in w.build_box_menu(pid).actions()]
    assert t("hh_menu") in texts

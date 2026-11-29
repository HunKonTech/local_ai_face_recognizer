"""Deceased flag and gender identity (add-genogram-style, person attributes)."""

from __future__ import annotations

import pytest

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.family_service import FamilyService, effective_deceased
from app.services.person_service import PersonService
from app.ui.dialogs.person_info_dialog import PersonInfoDialog, save_person_dialog


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "gp.db")


def _make(name="A", **kw) -> int:
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_effective_deceased():
    assert effective_deceased(False, "1994")
    assert effective_deceased(True, None)
    assert not effective_deceased(False, "  ")
    assert not effective_deceased(None, None)


def test_flag_and_identity_saved(db):
    pid = _make(gender="male")
    with session_scope() as s:
        PersonService(s).update_person(pid, is_deceased=True, gender_identity="nonbinary")
    with session_scope() as s:
        p = s.get(Person, pid)
        assert p.is_deceased is True
        assert p.gender_identity == "nonbinary"
        assert p.gender == "male"


def test_invalid_identity_is_cleared(db):
    pid = _make(gender_identity="intersex")
    with session_scope() as s:
        PersonService(s).update_person(pid, gender_identity="bogus")
    with session_scope() as s:
        assert s.get(Person, pid).gender_identity is None


def test_identity_does_not_change_relationship_naming(db):
    a = _make("A", gender="male", gender_identity="trans_female")
    b = _make("B", gender="female")
    with session_scope() as s:
        svc = FamilyService(s)
        svc.add_parent_child(a, b)
        s.commit()
    with session_scope() as s:
        text_with = FamilyService(s).describe_relationship(b, a)
        s.get(Person, a).gender_identity = None
        s.flush()
        text_without = FamilyService(s).describe_relationship(b, a)
    assert text_with == text_without


def _dialog(qtbot, pid):
    with session_scope() as s:
        dlg = PersonInfoDialog(s.get(Person, pid))
    qtbot.addWidget(dlg)
    return dlg


def test_death_date_locks_flag(db, qtbot):
    pid = _make()
    dlg = _dialog(qtbot, pid)
    assert dlg._deceased.isEnabled() and not dlg._deceased.isChecked()
    dlg._death_date.setText("1994")
    assert dlg._deceased.isChecked() and not dlg._deceased.isEnabled()
    dlg._death_date.setText("")
    assert dlg._deceased.isEnabled() and not dlg._deceased.isChecked()
    assert dlg.is_deceased() is False


def test_flag_without_date_round_trip(db, qtbot):
    pid = _make()
    dlg = _dialog(qtbot, pid)
    dlg._deceased.setChecked(True)
    dlg._gender_identity.setCurrentIndex(dlg._gender_identity.findData("intersex"))
    with session_scope() as s:
        save_person_dialog(pid, dlg, s)
    with session_scope() as s:
        p = s.get(Person, pid)
        assert p.is_deceased is True and p.gender_identity == "intersex"
    dlg2 = _dialog(qtbot, pid)
    assert dlg2._deceased.isChecked() and dlg2._deceased.isEnabled()

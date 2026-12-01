"""Health editor in the person dialog and the catalog dialog."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QInputDialog, QMessageBox

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.health_service import HealthService, PersonConditionInfo
from app.ui.dialogs.person_info_dialog import PersonInfoDialog, save_person_dialog


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "hui.db")


def _p(name="A"):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False)
        s.add(p)
        s.flush()
        return p.id


def _dialog(qtbot, pid):
    with session_scope() as s:
        dlg = PersonInfoDialog(s.get(Person, pid))
    qtbot.addWidget(dlg)
    return dlg


def test_add_two_conditions_and_reload(db, qtbot):
    pid = _p()
    dlg = _dialog(qtbot, pid)
    ed = dlg._health
    assert not ed.isChecked()  # collapsed by default
    ed.setChecked(True)
    ed._add_row(None)
    ed._add_row(None)
    r1, r2 = ed._rows
    r1.condition.setCurrentIndex(r1.condition.findData("diabetes"))
    r2.condition.setCurrentIndex(r2.condition.findData("depression"))
    r2.status.setCurrentIndex(r2.status.findData("suspected"))
    r2.onset.setText("2010")
    with session_scope() as s:
        save_person_dialog(pid, dlg, s)
    again = _dialog(qtbot, pid)
    vals = again._health.values()
    assert [(v.code, v.status, v.onset_date) for v in vals] == [
        ("diabetes", "active", ""), ("depression", "suspected", "2010")]
    assert "(2)" in again._health.title()


def test_untouched_editor_keeps_conditions(db, qtbot):
    pid = _p()
    with session_scope() as s:
        HealthService(s).set_person_conditions(pid, [PersonConditionInfo("cardiac", note="x")])
    dlg = _dialog(qtbot, pid)
    assert not dlg._health.changed()
    with session_scope() as s:
        save_person_dialog(pid, dlg, s)
    with session_scope() as s:
        assert [c.code for c in HealthService(s).person_conditions(pid)] == ["cardiac"]


def test_catalog_dialog_add_and_in_use(db, qtbot, monkeypatch):
    from app.ui.dialogs.health_catalog_dialog import HealthCatalogDialog

    pid = _p()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Migrén", True))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    dlg = HealthCatalogDialog()
    qtbot.addWidget(dlg)
    dlg._add()
    assert "u_1" in dlg._items
    with session_scope() as s:
        HealthService(s).set_person_conditions(pid, [PersonConditionInfo("u_1")])
    dlg._reload(select="u_1")
    assert dlg._buttons["health_catalog_delete"].isEnabled()
    dlg._delete()
    assert warnings and "u_1" in dlg._items
    dlg._reload(select="cardiac")
    assert not dlg._buttons["health_catalog_delete"].isEnabled()

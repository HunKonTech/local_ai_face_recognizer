"""Persons-tab table stays in sync with edits made elsewhere.

Regression test for the bug where a family code entered via the image
browser / sidebar PersonInfoDialog committed to the DB but the standalone
Persons table did not reload, so the change only surfaced the next time a
different person was saved through the Persons tab itself.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.person_service import PersonService
from app.ui.panels.persons_panel import COL_FAMILY_CODE, COL_ID, PersonsPanel


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "persons.db")


def _add_person(session, name: str) -> int:
    person = Person(name=name, is_auto_named=False)
    session.add(person)
    session.flush()
    return person.id


def _family_code_cell(panel: PersonsPanel, person_id: int) -> str:
    """Return the Family code cell text for *person_id* (id-based, not row index)."""
    table = panel._table
    for row in range(table.rowCount()):
        id_item = table.item(row, COL_ID)
        if id_item is not None and id_item.data(Qt.UserRole) == person_id:
            return table.item(row, COL_FAMILY_CODE).text()
    raise AssertionError(f"person {person_id} not in table")


def test_mark_stale_refreshes_when_visible(db, qtbot):
    with session_scope() as session:
        magdi = _add_person(session, "Abonyi Magdi")

    panel = PersonsPanel()
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)

    assert _family_code_cell(panel, magdi) == ""

    # Simulate an edit committed elsewhere (image browser / sidebar dialog).
    with session_scope() as session:
        PersonService(session).update_person(magdi, family_code="12/H")

    # The cross-tab refresh hook fires.  Because the panel is visible it must
    # reload immediately — no second save of another person required.
    panel.mark_stale()

    assert _family_code_cell(panel, magdi) == "12/H"


def test_mark_stale_defers_until_shown_when_hidden(db, qtbot):
    with session_scope() as session:
        gyurka = _add_person(session, "Barta Gyurka")

    panel = PersonsPanel()
    qtbot.addWidget(panel)
    # Never shown → hidden.  A stale edit should defer, not rebuild eagerly.
    assert not panel.isVisible()

    with session_scope() as session:
        PersonService(session).update_person(gyurka, family_code="7/H")

    panel.mark_stale()
    assert panel._needs_refresh is True
    # Not loaded yet: a hidden panel builds nothing until it is first shown
    # (start-up never pays for a hidden tab; perf task 3.2).
    assert panel._table.rowCount() == 0

    # Showing the tab consumes the pending refresh.
    panel.show()
    qtbot.waitExposed(panel)
    assert panel._needs_refresh is False
    assert _family_code_cell(panel, gyurka) == "7/H"


def test_only_unprotected_name_cell_is_editable(db, qtbot):
    from PySide6.QtWidgets import QStyleOptionViewItem, QWidget

    from app.ui.panels.persons_panel import COL_NAME

    with session_scope() as session:
        free = _add_person(session, "Szabad Ferenc")
        locked = Person(name="Ismeretlen", is_auto_named=False, is_protected=True)
        session.add(locked)
        session.flush()
        locked_id = locked.id

    panel = PersonsPanel()
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)
    table = panel._table
    delegate = table.itemDelegate()
    rows = {panel._pid_at_row(r): r for r in range(table.rowCount())}
    parent = QWidget()
    qtbot.addWidget(parent)
    opt = QStyleOptionViewItem()

    def editor(row, col):
        return delegate.createEditor(parent, opt, table.model().index(row, col))

    assert editor(rows[free], COL_NAME) is not None
    assert editor(rows[free], COL_FAMILY_CODE) is None
    assert editor(rows[locked_id], COL_NAME) is None

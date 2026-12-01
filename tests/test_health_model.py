"""Health condition tables (add-genogram-health-markings)."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from app.db.database import init_db, session_scope
from app.db.genogram_models import BUILTIN_HEALTH_CONDITIONS, HealthCondition, PersonCondition
from app.db.models import Person


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "h.db"
    init_db(path)
    return path


def _p(name):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False)
        s.add(p)
        s.flush()
        return p.id


def test_seed_twice_and_areas(db):
    init_db(db)
    with session_scope() as s:
        rows = s.query(HealthCondition).all()
        assert len(rows) == 22 == len(BUILTIN_HEALTH_CONDITIONS)
        assert {r.code for r in rows if r.area == "substance"} == {"substance", "alcohol"}
        assert all(r.is_builtin and r.color.startswith("#") for r in rows)


def test_person_delete_cascades_and_change_log(db):
    from app.services.change_watch_service import PROCESS_ORIGIN

    pid = _p("A")
    with session_scope() as s:
        s.execute(text("DELETE FROM change_log"))
    with session_scope() as s:
        s.add(PersonCondition(person_id=pid, condition_code="cardiac", status="active"))
    with session_scope() as s:
        rows = s.execute(text("SELECT table_name, row_id, op, origin FROM change_log")).all()
        assert ("person_conditions", pid, "I", PROCESS_ORIGIN) in rows
        s.delete(s.get(Person, pid))
    with session_scope() as s:
        assert s.query(PersonCondition).count() == 0

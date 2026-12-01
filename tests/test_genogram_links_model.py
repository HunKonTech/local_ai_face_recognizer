"""Emotional / acquaintance link tables (add-genogram-emotional-lines)."""

from __future__ import annotations

import sqlite3

import pytest
from sqlalchemy import text

from app.db.database import init_db, session_scope
from app.db.genogram_models import (
    BUILTIN_ACQUAINTANCE_CONTEXTS,
    EMOTIONAL_GROUPS,
    EMOTIONAL_TYPES,
    AcquaintanceContext,
    AcquaintanceLink,
    EmotionalLink,
)
from app.db.models import Person


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "links.db"
    init_db(path)
    return path


def _p(name):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False)
        s.add(p)
        s.flush()
        return p.id


def test_catalog_counts():
    groups = [g for g, _ in EMOTIONAL_TYPES.values()]
    assert len(EMOTIONAL_TYPES) == 40
    assert [groups.count(g) for g in EMOTIONAL_GROUPS] == [14, 2, 6, 10, 5, 3]


def test_old_db_gains_tables_and_seed_is_idempotent(tmp_path):
    path = tmp_path / "old.db"
    engine = init_db(path)
    engine.dispose()
    con = sqlite3.connect(path)
    for t in ("emotional_links", "acquaintance_links", "acquaintance_contexts"):
        con.execute(f"DROP TABLE {t}")
    con.commit()
    con.close()
    init_db(path)
    init_db(path)
    with session_scope() as s:
        assert s.query(AcquaintanceContext).count() == len(BUILTIN_ACQUAINTANCE_CONTEXTS)
        assert all(c.is_builtin for c in s.query(AcquaintanceContext))


def test_person_delete_cascades(db):
    a, b = _p("A"), _p("B")
    with session_scope() as s:
        s.add(EmotionalLink(person_a_id=a, person_b_id=b, subtype="close"))
        s.add(AcquaintanceLink(person_a_id=a, person_b_id=b, context_code="friend"))
    with session_scope() as s:
        s.delete(s.get(Person, b))
    with session_scope() as s:
        assert s.query(EmotionalLink).count() == 0
        assert s.query(AcquaintanceLink).count() == 0


def test_change_log_records_emotional_link(db):
    from app.services.change_watch_service import PROCESS_ORIGIN

    a, b = _p("A"), _p("B")
    with session_scope() as s:
        s.execute(text("DELETE FROM change_log"))
    with session_scope() as s:
        s.add(EmotionalLink(person_a_id=a, person_b_id=b, subtype="conflict"))
    with session_scope() as s:
        rows = s.execute(text("SELECT table_name, op, origin FROM change_log")).all()
    assert ("emotional_links", "I", PROCESS_ORIGIN) in rows

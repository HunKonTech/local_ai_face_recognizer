"""Family context tables (add-genogram-family-context)."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.db.database import init_db, session_scope
from app.db.genogram_models import (
    CulturalBackground,
    Household,
    HouseholdMember,
    PersonBackground,
    Pregnancy,
    TwinMember,
    TwinSet,
)
from app.db.models import Person


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "fc.db")


def _p(name):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False)
        s.add(p)
        s.flush()
        return p.id


def test_cascades_and_set_null(db):
    m, f, c = _p("M"), _p("F"), _p("C")
    with session_scope() as s:
        s.add(Pregnancy(mother_id=m, father_id=f, outcome="miscarriage"))
        ts = TwinSet(kind="identical")
        bg = CulturalBackground(name="Székely", pattern="waves")
        hh = Household(name="H")
        s.add_all([ts, bg, hh])
        s.flush()
        s.add(TwinMember(twin_set_id=ts.id, person_id=c))
        s.add(PersonBackground(person_id=c, background_id=bg.id))
        s.add(HouseholdMember(household_id=hh.id, person_id=c))
    with session_scope() as s:
        s.delete(s.get(Person, f))
        s.delete(s.get(Person, c))
    with session_scope() as s:
        preg = s.query(Pregnancy).one()
        assert preg.mother_id == m and preg.father_id is None
        assert s.query(TwinMember).count() == 0
        assert s.query(PersonBackground).count() == 0
        assert s.query(HouseholdMember).count() == 0


def test_one_twin_set_per_person(db):
    a = _p("A")
    with pytest.raises(IntegrityError):
        with session_scope() as s:
            t1, t2 = TwinSet(kind="fraternal"), TwinSet(kind="fraternal")
            s.add_all([t1, t2])
            s.flush()
            s.add(TwinMember(twin_set_id=t1.id, person_id=a))
            s.add(TwinMember(twin_set_id=t2.id, person_id=a))
            s.flush()


def test_pregnancy_change_logged(db):
    from app.services.change_watch_service import PROCESS_ORIGIN

    m = _p("M")
    with session_scope() as s:
        s.execute(text("DELETE FROM change_log"))
    with session_scope() as s:
        s.add(Pregnancy(mother_id=m, outcome="abortion"))
    with session_scope() as s:
        rows = s.execute(text("SELECT table_name, op, origin FROM change_log")).all()
    assert ("pregnancies", "I", PROCESS_ORIGIN) in rows

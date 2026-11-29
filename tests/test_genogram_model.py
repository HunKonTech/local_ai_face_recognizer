"""Genogram schema (add-genogram-style): new columns, migration, pets table."""

from __future__ import annotations

import sqlite3

import pytest
from sqlalchemy import text

from app.db.database import init_db, session_scope
from app.db.models import Person, Pet, Relationship, TaggedObject


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "geno.db"
    init_db(path)
    return path


def test_old_database_gains_genogram_columns(tmp_path):
    path = tmp_path / "old.db"
    engine = init_db(path)
    with session_scope() as s:
        a = Person(name="A", is_auto_named=False, death_date="1994")
        b = Person(name="B", is_auto_named=False)
        s.add_all([a, b])
        s.flush()
        s.add(Relationship(relationship_type="Spouse", person_a_id=a.id, person_b_id=b.id))
    engine.dispose()

    # Simulate a database created before this change.
    con = sqlite3.connect(path)
    for table, col in (
        ("persons", "is_deceased"), ("persons", "gender_identity"),
        ("relationships", "couple_status"), ("relationships", "parent_kind"),
        ("relationships", "order_a"), ("relationships", "order_b"),
    ):
        con.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
    con.execute("DROP TABLE pets")
    con.commit()
    con.close()

    init_db(path)
    with session_scope() as s:
        persons = s.query(Person).order_by(Person.id).all()
        assert [p.is_deceased for p in persons] == [False, False]
        assert all(p.gender_identity is None for p in persons)
        rel = s.query(Relationship).one()
        assert (rel.couple_status, rel.parent_kind, rel.order_a, rel.order_b) == (None,) * 4
        assert s.execute(text("SELECT COUNT(*) FROM pets")).scalar() == 0


def test_deleting_object_deletes_pet(db):
    with session_scope() as s:
        obj = TaggedObject(name="Dsin")
        s.add(obj)
        s.flush()
        s.add(Pet(object_id=obj.id, species="dog", birth_date="2012"))
        oid = obj.id
    with session_scope() as s:
        assert s.get(Pet, oid).species == "dog"
        s.delete(s.get(TaggedObject, oid))
    with session_scope() as s:
        assert s.get(Pet, oid) is None
        assert s.execute(text("SELECT COUNT(*) FROM pets")).scalar() == 0


def test_pet_deceased_from_death_date(db):
    assert Pet(death_date="2024").is_deceased
    assert not Pet(death_date="  ").is_deceased
    assert not Pet().is_deceased

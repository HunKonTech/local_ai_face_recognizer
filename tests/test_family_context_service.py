"""Family context services (add-genogram-family-context)."""

from __future__ import annotations

import pytest

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.family_context_service import (
    BackgroundService,
    BirthEventService,
    HouseholdService,
    TwinService,
    members_in_year,
)
from app.services.family_service import FamilyService


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "fcs.db")


def _p(name, **kw):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_birth_events_rules(db):
    m, f, s_ = _p("M"), _p("F"), _p("S")
    with session_scope() as s:
        svc = BirthEventService(s)
        with pytest.raises(ValueError):
            svc.save(None, outcome="miscarriage")
        with pytest.raises(ValueError):
            svc.save(None, mother_id=m, outcome="abortion", person_id=s_)
        e = svc.save(None, mother_id=m, father_id=f, outcome="miscarriage", event_date="1958")
        svc.save(None, mother_id=m, outcome="stillbirth", person_id=s_)
        s.commit()
    with session_scope() as s:
        assert len(BirthEventService(s).for_person(m)) == 2
        s.delete(s.get(Person, m))
    with session_scope() as s:
        svc = BirthEventService(s)
        assert svc.cleanup_orphans() == 0  # the DB trigger already removed it
        (left,) = svc.for_person(f)
        assert left.id == e.id and left.mother_id is None
    with session_scope() as s:
        assert s.query(Person).count() == 2  # events never created persons


def test_twins_triplets_warning_prune_and_suggestion(db):
    p, a, b, c, d = _p("P"), _p("A", birth_date="1950.03.12"), _p("B", birth_date="1950.03.12"), \
        _p("C"), _p("D")
    with session_scope() as s:
        fam = FamilyService(s)
        for k in (a, b, c):
            fam.add_parent_child(p, k)
        s.commit()
    with session_scope() as s:
        tw = TwinService(s)
        assert tw.suggestion_for(a) == [b]
        assert not tw.share_parent([a, d])
        ts = tw.save(None, "identical", [a, b, c])
        assert ts.members == (a, b, c)
        assert tw.suggestion_for(a) == []
        tw.save(None, "fraternal", [a, d])  # a leaves the triplets
        assert tw.set_of(b).members == (b, c)
        s.commit()
    with session_scope() as s:
        s.delete(s.get(Person, c))
    with session_scope() as s:
        tw = TwinService(s)
        assert tw.prune() == 0  # the DB trigger already removed the set of one
        assert tw.set_of(b) is None and tw.set_of(a).kind == "fraternal"


def test_backgrounds(db):
    a = _p("A")
    with session_scope() as s:
        svc = BackgroundService(s)
        sz = svc.save(None, "Székely", "waves", "#2e9e4f")
        sv = svc.save(None, "Sváb", "grid", "#888888")
        with pytest.raises(ValueError):
            svc.save(None, "székely", "dots", "#000000")
        svc.set_person_backgrounds(a, [sv.id, sz.id])
        assert svc.person_backgrounds(a) == [sv.id, sz.id]
        with pytest.raises(ValueError):
            svc.delete(sz.id)
        assert [x[1] for x in svc.for_persons({a})[a]] == ["Sváb", "Székely"]


def test_households_year(db):
    p, m, c = _p("P"), _p("M"), _p("C")
    with session_scope() as s:
        h = HouseholdService(s).save(None, name="H", start_date="1950",
                                     members=[(p, None, None), (m, None, None), (c, "1952", "1970")])
        s.commit()
    assert members_in_year(h, 1975) == [p, m]
    assert members_in_year(h, 1960) == [p, m, c]
    assert members_in_year(h, 1940) == []
    with session_scope() as s:
        assert [x.id for x in HouseholdService(s).for_person(c)] == [h.id]


def test_graph_layers_loaded_on_request(db):
    from app.services.family_tree_service import FamilyTreeService

    p, m, a, b = _p("P"), _p("M"), _p("A"), _p("B")
    with session_scope() as s:
        fam = FamilyService(s)
        fam.add_spouse(p, m)
        for k in (a, b):
            fam.add_parent_child(p, k)
            fam.add_parent_child(m, k)
        TwinService(s).save(None, "identical", [a, b])
        BirthEventService(s).save(None, mother_id=m, father_id=p, outcome="miscarriage")
        bg = BackgroundService(s).save(None, "Sváb", "grid", "#888888")
        BackgroundService(s).set_person_backgrounds(a, [bg.id])
        HouseholdService(s).save(None, members=[(p, None, None), (m, None, None)])
        s.commit()
    with session_scope() as s:
        tree = FamilyTreeService(s)
        g = tree.build_tree(p)
        assert g.twins[a][1] == "identical" and g.twins[b][0] == g.twins[a][0]
        assert g.events == [] and g.backgrounds == {} and g.households == []
        tree.attach_family_context(g, events=True, backgrounds=True, households=True)
    assert [e.outcome for e in g.events] == ["miscarriage"]
    assert g.backgrounds[a][0][1] == "Sváb"
    assert len(g.households) == 1

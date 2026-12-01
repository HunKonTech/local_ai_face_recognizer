"""Health service and graph data (add-genogram-health-markings)."""

from __future__ import annotations

import pytest

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.family_service import FamilyService
from app.services.family_tree_service import FamilyTreeService
from app.services.health_service import HealthService
from app.services.health_service import PersonConditionInfo as PCI


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "hs.db")


def _p(name):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False)
        s.add(p)
        s.flush()
        return p.id


def test_catalog_rules(db):
    a = _p("A")
    with session_scope() as s:
        svc = HealthService(s)
        mig = svc.add_condition("Migrén", "#008080", "illness")
        assert mig.code == "u_1" and not mig.is_builtin
        svc.update_condition("cardiac", color="#ff0000")
        with pytest.raises(ValueError):
            svc.update_condition("cardiac", name="X")
        with pytest.raises(ValueError):
            svc.delete_condition("cardiac")
        svc.set_person_conditions(a, [PCI(mig.code)])
        with pytest.raises(ValueError):
            svc.delete_condition(mig.code)
        svc.set_person_conditions(a, [])
        svc.delete_condition(mig.code)
        assert len(svc.catalog()) == 22


def test_person_conditions_order_and_status(db):
    a = _p("A")
    with session_scope() as s:
        svc = HealthService(s)
        svc.set_person_conditions(a, [
            PCI("diabetes"), PCI("depression", "suspected", "2010"), PCI("diabetes"),
            PCI("bogus"), PCI("alcohol", "weird"),
        ])
        got = svc.person_conditions(a)
    assert [c.code for c in got] == ["diabetes", "depression", "alcohol"]
    assert got[1].status == "suspected" and got[1].onset_date == "2010"
    assert got[2].status == "active"


def test_graph_conditions_only_when_attached(db):
    a, b = _p("A"), _p("B")
    with session_scope() as s:
        FamilyService(s).add_spouse(a, b)
        HealthService(s).set_person_conditions(a, [PCI("cardiac"), PCI("alcohol", "remission")])
        s.commit()
    with session_scope() as s:
        tree = FamilyTreeService(s)
        g = tree.build_tree(a)
        assert g.conditions == {}
        tree.attach_health(g)
    assert g.conditions[a] == (("cardiac", "#e53935", "illness", "active"),
                               ("alcohol", "#8b4513", "substance", "remission"))
    assert b not in g.conditions

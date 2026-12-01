"""Emotional / acquaintance link services (add-genogram-emotional-lines)."""

from __future__ import annotations

import pytest

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.acquaintance_service import AcquaintanceService
from app.services.emotional_link_service import EmotionalLinkService


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "ls.db")


def _p(name, **kw):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_emotional_two_periods_and_rules(db):
    a, b = _p("A"), _p("B")
    with session_scope() as s:
        svc = EmotionalLinkService(s)
        svc.add(a, b, "close", start_date="1990", end_date="2000")
        svc.add(b, a, "cutoff", start_date="2000")
        with pytest.raises(ValueError):
            svc.add(a, a, "close")
        with pytest.raises(ValueError):
            svc.add(a, b, "bogus")
        ctrl = svc.add(b, a, "controlling")
        s.commit()
    with session_scope() as s:
        links = EmotionalLinkService(s).for_person(a)
        assert len(links) == 3
        cut = next(x for x in links if x.subtype == "cutoff")
        assert (cut.person_a_id, cut.person_b_id) == (min(a, b), max(a, b))  # undirected sorted
        c = next(x for x in links if x.id == ctrl.id)
        assert (c.person_a_id, c.person_b_id) == (b, a)  # directed kept
        assert EmotionalLinkService(s).delete(c.id)


def test_contexts_rules(db):
    a, b = _p("A"), _p("B")
    with session_scope() as s:
        svc = AcquaintanceService(s)
        team = svc.add_context("Teammate")
        assert team.code == "u_1" and not team.is_builtin
        svc.add(a, b, team.code)
        with pytest.raises(ValueError):
            svc.delete_context(team.code)
        with pytest.raises(ValueError):
            svc.delete_context("friend")
        other = svc.add_context("Club")
        svc.rename_context(other.code, "Klub")
        svc.delete_context(other.code)
        assert [c.code for c in svc.contexts()][:6] == [
            "friend", "colleague", "classmate", "comrade", "neighbour", "other"
        ]


def test_links_two_contexts_no_duplicate(db):
    a, b = _p("A"), _p("B")
    with session_scope() as s:
        svc = AcquaintanceService(s)
        svc.add(a, b, "classmate", start_date="1980", end_date="1984")
        svc.add(b, a, "colleague", start_date="1995")
        svc.add(a, b, "colleague", start_date="1995")
        svc.add(a, b, "colleague")
        svc.add(b, a, "colleague")
        with pytest.raises(ValueError):
            svc.add(a, a)
        assert len(svc.for_person(a)) == 3


def test_friend_code_suggestion_and_append(db):
    f = _p("F", family_code="X1")
    assert AcquaintanceService.suggest_friend_code("C81,C82") == "C81B"
    assert AcquaintanceService.suggest_friend_code(None) is None
    with session_scope() as s:
        svc = AcquaintanceService(s)
        svc.append_friend_code(f, "C81B")
        svc.append_friend_code(f, "c81b")
    with session_scope() as s:
        assert s.get(Person, f).family_code == "X1,C81B"

"""Emotional / acquaintance data on the tree graph and its filters."""

from __future__ import annotations

import pytest

from app.db.database import init_db, session_scope
from app.db.models import Person
from app.services.acquaintance_service import AcquaintanceService
from app.services.emotional_link_service import EmotionalLinkService
from app.services.family_service import FamilyService
from app.services.family_tree_service import FamilyTreeService
from app.services.tree_view_service import (
    apply_acquaintances,
    emotional_codes,
    emotional_edges,
    filter_graph,
    valid_in_year,
)


@pytest.fixture()
def db(tmp_path):
    init_db(tmp_path / "lg.db")


def _p(name, **kw):
    with session_scope() as s:
        p = Person(name=name, is_auto_named=False, **kw)
        s.add(p)
        s.flush()
        return p.id


def test_valid_in_year():
    assert valid_in_year("1990", "2000", 1995)
    assert not valid_in_year("2000", None, 1995)
    assert valid_in_year(None, None, 1995)
    assert valid_in_year(None, "1999", 1995) and not valid_in_year(None, "1990", 1995)
    assert valid_in_year("1990-es évek", None, 1995)
    assert valid_in_year("2000", None, None)


def test_emotional_codes():
    assert emotional_codes("off", ["positive"]) == set()
    pos = emotional_codes("filter", ["positive"])
    assert "harmony" in pos and "hostile" not in pos
    assert "hostile" in emotional_codes("filter", ["hostile"])
    assert len(emotional_codes("all", [])) == 40


def test_graph_carries_links_and_explicit_acquaintance(db):
    a, b, c, out = _p("A"), _p("B"), _p("C"), _p("Out")
    with session_scope() as s:
        FamilyService(s).add_spouse(a, b)
        FamilyService(s).add_parent_child(a, c)
        em = EmotionalLinkService(s)
        em.add(a, b, "close", start_date="1990", end_date="2000")
        em.add(a, b, "cutoff", start_date="2000")
        em.add(a, c, "hostile")
        acq = AcquaintanceService(s)
        acq.add(a, out, "colleague", start_date="1995")
        acq.add(a, b, "classmate")  # both in family: still one line
        s.commit()
    with session_scope() as s:
        graph = FamilyTreeService(s).build_tree(a)
    assert len(graph.emotional) == 3
    assert out in graph.friend_nodes and out in graph.friends[a]
    assert graph.acquaintances[tuple(sorted((a, out)))] == [("colleague", "1995", None)]

    shown = filter_graph(graph, set(graph.nodes))
    apply_acquaintances(shown, graph, "all")
    assert out in shown.nodes
    pairs = [frozenset(e) for e in shown.friend_edges]
    assert len(pairs) == len(set(pairs))
    assert frozenset((a, out)) in pairs and frozenset((a, b)) in pairs

    vis = set(graph.nodes)
    in_1995 = emotional_edges(graph, "all", [], 1995, vis)
    assert sorted(e.subtype for e in in_1995) == ["close", "hostile"]
    assert [e.subtype for e in emotional_edges(graph, "filter", ["positive"], None, vis)] == []
    assert len(emotional_edges(graph, "all", [], None, vis - {c})) == 2

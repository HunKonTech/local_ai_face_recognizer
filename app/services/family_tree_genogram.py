"""Genogram data for a built family tree graph (add-genogram-style).

Kept apart from ``family_tree_service`` so that module stays small: fills
``couple_status``, ``parent_kind``, ``spouse_order`` (one bulk query over the
relationships table) and, on request, ``pets``.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.db.models import (
    OBJECT_ROLE_FAMILY,
    OBJECT_ROLE_OWNER,
    ObjectPersonLink,
    Pet,
    Relationship,
    TaggedObject,
)
from app.services.marriage_order import SpouseLink, resolve_spouse_order

log = logging.getLogger(__name__)

_REL_SPOUSE = "Spouse"
_REL_PARENT_CHILD = "ParentChild"
PET_OWNER_ROLES = (OBJECT_ROLE_OWNER, OBJECT_ROLE_FAMILY)


def attach_relationship_types(session: Session, graph, included: set[int], persons: dict) -> None:
    """Fill couple status, parent kind and per-person spouse order."""
    if not included:
        return
    rows = (
        session.query(
            Relationship.relationship_type,
            Relationship.person_a_id,
            Relationship.person_b_id,
            Relationship.couple_status,
            Relationship.parent_kind,
            Relationship.order_a,
            Relationship.order_b,
            Relationship.start_date,
        )
        .filter(Relationship.relationship_type.in_((_REL_SPOUSE, _REL_PARENT_CHILD)))
        .all()
    )
    links: dict[int, list[SpouseLink]] = {}

    def _code(pid: int):
        p = persons.get(pid)
        return p.family_code if p is not None else None

    for rtype, a, b, status, kind, order_a, order_b, start in rows:
        if a not in included or b not in included:
            continue
        if rtype == _REL_PARENT_CHILD:
            if kind:
                graph.parent_kind[(a, b)] = kind
            continue
        if status:
            graph.couple_status[tuple(sorted((a, b)))] = status
        links.setdefault(a, []).append(SpouseLink(b, start, order_a, _code(b)))
        links.setdefault(b, []).append(SpouseLink(a, start, order_b, _code(a)))
    for pid, person_links in links.items():
        if len(person_links) > 1:
            graph.spouse_order[pid] = tuple(resolve_spouse_order(_code(pid), person_links))


def attach_pets(session: Session, graph) -> None:
    """Fill ``graph.pets``: owner id -> pets linked as owner/family."""
    from app.services.family_tree_service import PetNode

    owners = set(graph.nodes)
    if not owners:
        return
    try:
        rows = (
            session.query(Pet, TaggedObject.name, ObjectPersonLink.person_id)
            .join(TaggedObject, TaggedObject.id == Pet.object_id)
            .join(ObjectPersonLink, ObjectPersonLink.object_id == Pet.object_id)
            .filter(ObjectPersonLink.role.in_(PET_OWNER_ROLES))
            .all()
        )
    except Exception:  # noqa: BLE001 - pets are optional decoration
        log.exception("Could not load pets")
        return
    by_pet: dict[int, tuple] = {}
    for pet, name, person_id in rows:
        entry = by_pet.setdefault(pet.object_id, (pet, name, []))
        if person_id not in entry[2]:
            entry[2].append(person_id)
    pets: dict[int, list] = {}
    for oid, (pet, name, person_ids) in sorted(by_pet.items()):
        visible = tuple(sorted(p for p in person_ids if p in owners))
        if not visible:
            continue
        node = PetNode(
            object_id=oid, name=name, species=pet.species, sex=pet.sex,
            birth_date=pet.birth_date, death_date=pet.death_date, owner_ids=visible,
        )
        for owner in visible:
            pets.setdefault(owner, []).append(node)
    graph.pets = {owner: tuple(v) for owner, v in pets.items()}


# ---------------------------------------------------------------------------
# Emotional layer + acquaintances (add-genogram-emotional-lines)
# ---------------------------------------------------------------------------


def merge_acquaintances(session: Session, graph, friends: dict, included: set[int]) -> None:
    """Add explicit acquaintance links to the code-derived *friends* map.

    *friends* (anchor -> set of friends) is updated in place in both
    directions, so an explicit link behaves like a family-code friend.
    ``graph.acquaintances`` gets every pair's contexts; code-derived pairs get
    an unspecified (``None``) context entry.
    """
    from app.services.acquaintance_service import AcquaintanceService

    for anchor, fs in list(friends.items()):
        for f in fs:
            graph.acquaintances.setdefault(tuple(sorted((anchor, f))), []).append((None, None, None))
    try:
        svc = AcquaintanceService(session)
        graph.context_names = {c.code: (c.name_en, c.name_hu) for c in svc.contexts()}
        links = svc.touching(set(included))
    except Exception:  # noqa: BLE001 - decoration only
        log.exception("Could not load acquaintance links")
        return
    for link in links:
        a, b = link.person_a_id, link.person_b_id
        friends.setdefault(a, set()).add(b)
        friends.setdefault(b, set()).add(a)
        entry = (link.context_code, link.start_date, link.end_date)
        ctx = graph.acquaintances.setdefault((a, b), [])
        if entry not in ctx:
            ctx.append(entry)


def attach_emotional(session: Session, graph, person_ids: set[int]) -> None:
    """``graph.emotional``: links among *person_ids* (one query)."""
    from app.services.emotional_link_service import EmotionalLinkService

    try:
        graph.emotional = EmotionalLinkService(session).among(set(person_ids))
    except Exception:  # noqa: BLE001 - decoration only
        log.exception("Could not load emotional links")
        graph.emotional = []


# ---------------------------------------------------------------------------
# Health markings (add-genogram-health-markings)
# ---------------------------------------------------------------------------


def attach_health(session: Session, graph) -> None:
    """``graph.conditions``: pid -> ((code, colour, area, status), ...).

    Called only when the health layer is shown or exported, so health data is
    not read for ordinary use.
    """
    from app.services.health_service import HealthService

    ids = set(graph.nodes)
    try:
        found = HealthService(session).conditions_for(ids)
    except Exception:  # noqa: BLE001 - decoration only
        log.exception("Could not load health conditions")
        found = {}
    graph.conditions = {pid: tuple(v) for pid, v in found.items()}


# ---------------------------------------------------------------------------
# Family context (add-genogram-family-context)
# ---------------------------------------------------------------------------


def attach_twins(session: Session, graph) -> None:
    """``graph.twins``: pid -> (set_id, kind) for persons in the graph (always loaded)."""
    from app.services.family_context_service import TwinService

    try:
        graph.twins = TwinService(session).sets_among(set(graph.nodes))
    except Exception:  # noqa: BLE001
        log.exception("Could not load twins")
        graph.twins = {}


def attach_family_context(session: Session, graph, *, events: bool = False,
                          backgrounds: bool = False, households: bool = False) -> None:
    """Optional layers, each loaded only when shown or exported."""
    from app.services.family_context_service import (
        BackgroundService,
        BirthEventService,
        HouseholdService,
    )

    ids = set(graph.nodes)
    try:
        if events:
            graph.events = [
                e for e in BirthEventService(session).for_parents(ids)
                if (e.mother_id in ids or e.father_id in ids)
            ]
        if backgrounds:
            graph.backgrounds = BackgroundService(session).for_persons(ids)
        if households:
            graph.households = HouseholdService(session).touching(ids)
    except Exception:  # noqa: BLE001 - decoration only
        log.exception("Could not load family context layers")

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

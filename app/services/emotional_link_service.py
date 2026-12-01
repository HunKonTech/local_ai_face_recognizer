"""Emotional links between persons (add-genogram-emotional-lines)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.db.genogram_models import EMOTIONAL_TYPES, EmotionalLink, is_directed
from app.db.models import Person

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmotionalLinkInfo:
    id: int
    person_a_id: int
    person_b_id: int
    subtype: str
    start_date: Optional[str]
    end_date: Optional[str]
    note: Optional[str]

    def other(self, pid: int) -> int:
        return self.person_b_id if self.person_a_id == pid else self.person_a_id


def _clean(v: Optional[str]) -> Optional[str]:
    return (v or "").strip() or None


def _info(link: EmotionalLink) -> EmotionalLinkInfo:
    return EmotionalLinkInfo(
        link.id, link.person_a_id, link.person_b_id, link.subtype,
        link.start_date, link.end_date, link.note,
    )


class EmotionalLinkService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def _validate(self, a: int, b: int, subtype: str) -> tuple[int, int]:
        if a == b:
            raise ValueError("A person cannot have an emotional link to themself.")
        if subtype not in EMOTIONAL_TYPES:
            raise ValueError(f"Unknown emotional type: {subtype!r}")
        for pid in (a, b):
            if self._session.get(Person, pid) is None:
                raise ValueError(f"Person id={pid} not found")
        # Undirected types are stored in id order so A-B equals B-A.
        return (a, b) if is_directed(subtype) else tuple(sorted((a, b)))

    def add(self, a: int, b: int, subtype: str, *, start_date=None, end_date=None,
            note=None) -> EmotionalLinkInfo:
        a, b = self._validate(a, b, subtype)
        link = EmotionalLink(
            person_a_id=a, person_b_id=b, subtype=subtype,
            start_date=_clean(start_date), end_date=_clean(end_date), note=_clean(note),
        )
        self._session.add(link)
        self._session.flush()
        return _info(link)

    def update(self, link_id: int, a: int, b: int, subtype: str, *, start_date=None,
               end_date=None, note=None) -> EmotionalLinkInfo:
        link = self._session.get(EmotionalLink, link_id)
        if link is None:
            raise ValueError(f"Emotional link id={link_id} not found")
        a, b = self._validate(a, b, subtype)
        link.person_a_id, link.person_b_id, link.subtype = a, b, subtype
        link.start_date, link.end_date = _clean(start_date), _clean(end_date)
        link.note = _clean(note)
        self._session.flush()
        return _info(link)

    def delete(self, link_id: int) -> bool:
        link = self._session.get(EmotionalLink, link_id)
        if link is None:
            return False
        self._session.delete(link)
        self._session.flush()
        return True

    def for_person(self, pid: int) -> list[EmotionalLinkInfo]:
        rows = (
            self._session.query(EmotionalLink)
            .filter(or_(EmotionalLink.person_a_id == pid, EmotionalLink.person_b_id == pid))
            .order_by(EmotionalLink.id)
            .all()
        )
        return [_info(r) for r in rows]

    def among(self, person_ids: set[int]) -> list[EmotionalLinkInfo]:
        if not person_ids:
            return []
        ids = list(person_ids)
        rows = (
            self._session.query(EmotionalLink)
            .filter(EmotionalLink.person_a_id.in_(ids), EmotionalLink.person_b_id.in_(ids))
            .order_by(EmotionalLink.id)
            .all()
        )
        return [_info(r) for r in rows]

"""Acquaintance links and their contexts (add-genogram-emotional-lines)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.db.genogram_models import AcquaintanceContext, AcquaintanceLink
from app.db.models import Person

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AcquaintanceInfo:
    id: int
    person_a_id: int
    person_b_id: int
    context_code: Optional[str]
    start_date: Optional[str]
    end_date: Optional[str]
    note: Optional[str]

    def other(self, pid: int) -> int:
        return self.person_b_id if self.person_a_id == pid else self.person_a_id


@dataclass(frozen=True)
class ContextInfo:
    code: str
    name_en: str
    name_hu: str
    is_builtin: bool

    def name(self, lang: str = "hu") -> str:
        return self.name_hu if lang == "hu" else self.name_en


def _clean(v: Optional[str]) -> Optional[str]:
    return (v or "").strip() or None


def _info(link: AcquaintanceLink) -> AcquaintanceInfo:
    return AcquaintanceInfo(
        link.id, link.person_a_id, link.person_b_id, link.context_code,
        link.start_date, link.end_date, link.note,
    )


class AcquaintanceService:
    def __init__(self, session: Session) -> None:
        self._session = session

    # -- contexts --------------------------------------------------------

    def contexts(self) -> list[ContextInfo]:
        rows = self._session.query(AcquaintanceContext).order_by(
            AcquaintanceContext.sort_order, AcquaintanceContext.code
        ).all()
        return [ContextInfo(r.code, r.name_en, r.name_hu, bool(r.is_builtin)) for r in rows]

    def add_context(self, name: str) -> ContextInfo:
        name = (name or "").strip()
        if not name:
            raise ValueError("Empty context name.")
        codes = [c for (c,) in self._session.query(AcquaintanceContext.code).all()]
        nums = [int(m.group(1)) for c in codes if (m := re.fullmatch(r"u_(\d+)", c))]
        code = f"u_{max(nums, default=0) + 1}"
        order = (self._session.query(func.max(AcquaintanceContext.sort_order)).scalar() or 0) + 1
        self._session.add(
            AcquaintanceContext(code=code, name_en=name, name_hu=name, sort_order=order)
        )
        self._session.flush()
        return ContextInfo(code, name, name, False)

    def rename_context(self, code: str, name: str) -> None:
        ctx = self._session.get(AcquaintanceContext, code)
        if ctx is None:
            raise ValueError(f"Unknown context {code!r}")
        if ctx.is_builtin:
            raise ValueError("Built-in contexts cannot be renamed.")
        name = (name or "").strip()
        if not name:
            raise ValueError("Empty context name.")
        ctx.name_en = ctx.name_hu = name
        self._session.flush()

    def context_usage(self, code: str) -> int:
        return self._session.query(AcquaintanceLink).filter(
            AcquaintanceLink.context_code == code
        ).count()

    def delete_context(self, code: str) -> None:
        ctx = self._session.get(AcquaintanceContext, code)
        if ctx is None:
            return
        if ctx.is_builtin:
            raise ValueError("Built-in contexts cannot be deleted.")
        used = self.context_usage(code)
        if used:
            raise ValueError(f"The context is used by {used} acquaintance link(s).")
        self._session.delete(ctx)
        self._session.flush()

    # -- links -----------------------------------------------------------

    def _pair(self, a: int, b: int) -> tuple[int, int]:
        if a == b:
            raise ValueError("A person cannot be their own acquaintance.")
        for pid in (a, b):
            if self._session.get(Person, pid) is None:
                raise ValueError(f"Person id={pid} not found")
        return tuple(sorted((a, b)))

    def add(self, a: int, b: int, context_code: Optional[str] = None, *, start_date=None,
            end_date=None, note=None) -> AcquaintanceInfo:
        """Store a link; the same pair + context + start date is not duplicated."""
        a, b = self._pair(a, b)
        if context_code is not None and self._session.get(AcquaintanceContext, context_code) is None:
            raise ValueError(f"Unknown context {context_code!r}")
        start = _clean(start_date)
        q = self._session.query(AcquaintanceLink).filter(
            AcquaintanceLink.person_a_id == a, AcquaintanceLink.person_b_id == b
        )
        q = q.filter(
            AcquaintanceLink.context_code.is_(None) if context_code is None
            else AcquaintanceLink.context_code == context_code
        )
        q = q.filter(
            AcquaintanceLink.start_date.is_(None) if start is None
            else AcquaintanceLink.start_date == start
        )
        existing = q.first()
        if existing is not None:
            if end_date is not None:
                existing.end_date = _clean(end_date)
            if note is not None:
                existing.note = _clean(note)
            self._session.flush()
            return _info(existing)
        link = AcquaintanceLink(
            person_a_id=a, person_b_id=b, context_code=context_code,
            start_date=start, end_date=_clean(end_date), note=_clean(note),
        )
        self._session.add(link)
        self._session.flush()
        return _info(link)

    def update(self, link_id: int, context_code: Optional[str], *, start_date=None,
               end_date=None, note=None) -> AcquaintanceInfo:
        link = self._session.get(AcquaintanceLink, link_id)
        if link is None:
            raise ValueError(f"Acquaintance link id={link_id} not found")
        link.context_code = context_code
        link.start_date, link.end_date = _clean(start_date), _clean(end_date)
        link.note = _clean(note)
        self._session.flush()
        return _info(link)

    def delete(self, link_id: int) -> bool:
        link = self._session.get(AcquaintanceLink, link_id)
        if link is None:
            return False
        self._session.delete(link)
        self._session.flush()
        return True

    def for_person(self, pid: int) -> list[AcquaintanceInfo]:
        rows = self._session.query(AcquaintanceLink).filter(
            or_(AcquaintanceLink.person_a_id == pid, AcquaintanceLink.person_b_id == pid)
        ).order_by(AcquaintanceLink.id).all()
        return [_info(r) for r in rows]

    def touching(self, person_ids: set[int]) -> list[AcquaintanceInfo]:
        """Links with at least one end in *person_ids*."""
        if not person_ids:
            return []
        ids = list(person_ids)
        rows = self._session.query(AcquaintanceLink).filter(
            or_(AcquaintanceLink.person_a_id.in_(ids), AcquaintanceLink.person_b_id.in_(ids))
        ).all()
        return [_info(r) for r in rows]

    # -- friend family code ---------------------------------------------

    @staticmethod
    def suggest_friend_code(anchor_code: Optional[str], scheme=None) -> Optional[str]:
        """``<first anchor code><friend letter>``, or None when not possible."""
        from app.services.family_code_schemes import get_active_scheme

        scheme = scheme or get_active_scheme()
        letter = (scheme.friend_letter or "").strip()
        first = next((c.strip() for c in (anchor_code or "").split(",") if c.strip()), "")
        if not letter or not first:
            return None
        return f"{first}{letter}"

    def append_friend_code(self, person_id: int, code: str) -> None:
        """Add *code* to the person's family codes (through PersonService)."""
        from app.services.person_service import PersonService

        person = self._session.get(Person, person_id)
        if person is None:
            raise ValueError(f"Person id={person_id} not found")
        codes = [c.strip() for c in (person.family_code or "").split(",") if c.strip()]
        if code.upper() in (c.upper() for c in codes):
            return
        PersonService(self._session).update_person(
            person_id, family_code=",".join([*codes, code])
        )

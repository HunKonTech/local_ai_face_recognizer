"""Health condition catalog and person conditions (add-genogram-health-markings)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.genogram_models import (
    HEALTH_AREAS,
    HEALTH_STATUSES,
    HealthCondition,
    PersonCondition,
)
from app.db.models import Person


@dataclass(frozen=True)
class ConditionInfo:
    code: str
    name_en: str
    name_hu: str
    color: str
    area: str
    is_builtin: bool

    def name(self, lang: str = "hu") -> str:
        return self.name_hu if lang == "hu" else self.name_en


@dataclass(frozen=True)
class PersonConditionInfo:
    code: str
    status: str = "active"
    onset_date: Optional[str] = None
    note: Optional[str] = None


def _clean(v: Optional[str]) -> Optional[str]:
    return (v or "").strip() or None


def _info(c: HealthCondition) -> ConditionInfo:
    return ConditionInfo(c.code, c.name_en, c.name_hu, c.color, c.area, bool(c.is_builtin))


class HealthService:
    def __init__(self, session: Session) -> None:
        self._session = session

    # -- catalog ---------------------------------------------------------

    def catalog(self) -> list[ConditionInfo]:
        rows = self._session.query(HealthCondition).order_by(
            HealthCondition.sort_order, HealthCondition.code
        ).all()
        return [_info(r) for r in rows]

    def add_condition(self, name: str, color: str, area: str) -> ConditionInfo:
        name = (name or "").strip()
        if not name:
            raise ValueError("Empty condition name.")
        if area not in HEALTH_AREAS:
            raise ValueError(f"Unknown area {area!r}")
        codes = [c for (c,) in self._session.query(HealthCondition.code).all()]
        nums = [int(m.group(1)) for c in codes if (m := re.fullmatch(r"u_(\d+)", c))]
        code = f"u_{max(nums, default=0) + 1}"
        order = (self._session.query(func.max(HealthCondition.sort_order)).scalar() or 0) + 1
        row = HealthCondition(code=code, name_en=name, name_hu=name, color=color, area=area,
                              sort_order=order, is_builtin=False)
        self._session.add(row)
        self._session.flush()
        return _info(row)

    def update_condition(self, code: str, *, name: Optional[str] = None,
                         color: Optional[str] = None, area: Optional[str] = None) -> None:
        row = self._session.get(HealthCondition, code)
        if row is None:
            raise ValueError(f"Unknown condition {code!r}")
        if row.is_builtin and (name is not None or area is not None):
            raise ValueError("Built-in conditions can only be recoloured.")
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("Empty condition name.")
            row.name_en = row.name_hu = name
        if area is not None:
            if area not in HEALTH_AREAS:
                raise ValueError(f"Unknown area {area!r}")
            row.area = area
        if color is not None:
            row.color = color
        self._session.flush()

    def usage(self, code: str) -> int:
        return self._session.query(PersonCondition).filter(
            PersonCondition.condition_code == code
        ).count()

    def delete_condition(self, code: str) -> None:
        row = self._session.get(HealthCondition, code)
        if row is None:
            return
        if row.is_builtin:
            raise ValueError("Built-in conditions cannot be deleted.")
        used = self.usage(code)
        if used:
            raise ValueError(f"The condition is assigned to {used} person(s).")
        self._session.delete(row)
        self._session.flush()

    # -- person conditions -----------------------------------------------

    def person_conditions(self, person_id: int) -> list[PersonConditionInfo]:
        rows = self._session.query(PersonCondition).filter(
            PersonCondition.person_id == person_id
        ).order_by(PersonCondition.sort_order).all()
        return [PersonConditionInfo(r.condition_code, r.status, r.onset_date, r.note) for r in rows]

    def set_person_conditions(self, person_id: int,
                              items: Iterable[PersonConditionInfo]) -> None:
        """Replace the person's conditions with *items* (order kept, each code once)."""
        if self._session.get(Person, person_id) is None:
            raise ValueError(f"Person id={person_id} not found")
        known = {c for (c,) in self._session.query(HealthCondition.code).all()}
        self._session.query(PersonCondition).filter(
            PersonCondition.person_id == person_id
        ).delete(synchronize_session="fetch")
        seen: set[str] = set()
        for i, item in enumerate(items):
            if item.code in seen or item.code not in known:
                continue
            seen.add(item.code)
            self._session.add(PersonCondition(
                person_id=person_id, condition_code=item.code,
                status=item.status if item.status in HEALTH_STATUSES else "active",
                onset_date=_clean(item.onset_date), note=_clean(item.note), sort_order=i,
            ))
        self._session.flush()

    def conditions_for(self, person_ids: set[int]) -> dict[int, list[tuple]]:
        """``pid -> [(code, color, area, status)]`` in assigned order (one query)."""
        if not person_ids:
            return {}
        rows = (
            self._session.query(
                PersonCondition.person_id, PersonCondition.condition_code,
                HealthCondition.color, HealthCondition.area, PersonCondition.status,
            )
            .join(HealthCondition, HealthCondition.code == PersonCondition.condition_code)
            .filter(PersonCondition.person_id.in_(list(person_ids)))
            .order_by(PersonCondition.person_id, PersonCondition.sort_order)
            .all()
        )
        out: dict[int, list[tuple]] = {}
        for pid, code, color, area, status in rows:
            out.setdefault(pid, []).append((code, color, area, status))
        return out

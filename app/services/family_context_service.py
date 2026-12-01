"""Birth events, twins, cultural backgrounds and households (add-genogram-family-context).

One module with four small services; the design's per-topic file names
(``birth_event_service`` …) were merged to keep related rules together.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.db.genogram_models import (
    BACKGROUND_PATTERNS,
    PREGNANCY_OUTCOMES,
    TWIN_KINDS,
    CulturalBackground,
    Household,
    HouseholdMember,
    PersonBackground,
    Pregnancy,
    TwinMember,
    TwinSet,
)
from app.db.models import Person, Relationship

log = logging.getLogger(__name__)


def _clean(v: Optional[str]) -> Optional[str]:
    return (v or "").strip() or None


# ---------------------------------------------------------------------------
# Birth events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BirthEventInfo:
    id: int
    mother_id: Optional[int]
    father_id: Optional[int]
    outcome: str
    event_date: Optional[str]
    sex: Optional[str]
    gestation_weeks: Optional[int]
    person_id: Optional[int]
    note: Optional[str]


def _event(p: Pregnancy) -> BirthEventInfo:
    return BirthEventInfo(p.id, p.mother_id, p.father_id, p.outcome, p.event_date, p.sex,
                          p.gestation_weeks, p.person_id, p.note)


class BirthEventService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def _check(self, mother, father, outcome, person_id):  # noqa: ANN001
        if mother is None and father is None:
            raise ValueError("A birth event needs a mother or a father.")
        if outcome not in PREGNANCY_OUTCOMES:
            raise ValueError(f"Unknown outcome {outcome!r}")
        if person_id is not None and outcome != "stillbirth":
            raise ValueError("Only a stillbirth can be linked to a person.")
        for pid in (mother, father, person_id):
            if pid is not None and self._session.get(Person, pid) is None:
                raise ValueError(f"Person id={pid} not found")

    def save(self, event_id: Optional[int], *, mother_id=None, father_id=None,
             outcome="pregnancy", event_date=None, sex=None, gestation_weeks=None,
             person_id=None, note=None) -> BirthEventInfo:
        self._check(mother_id, father_id, outcome, person_id)
        row = Pregnancy() if event_id is None else self._session.get(Pregnancy, event_id)
        if row is None:
            raise ValueError(f"Birth event id={event_id} not found")
        row.mother_id, row.father_id, row.outcome = mother_id, father_id, outcome
        row.event_date, row.sex = _clean(event_date), (sex or None)
        row.gestation_weeks = int(gestation_weeks) if gestation_weeks else None
        row.person_id, row.note = person_id, _clean(note)
        if event_id is None:
            self._session.add(row)
        self._session.flush()
        return _event(row)

    def delete(self, event_id: int) -> bool:
        row = self._session.get(Pregnancy, event_id)
        if row is None:
            return False
        self._session.delete(row)
        self._session.flush()
        return True

    def for_person(self, pid: int) -> list[BirthEventInfo]:
        rows = self._session.query(Pregnancy).filter(
            or_(Pregnancy.mother_id == pid, Pregnancy.father_id == pid)
        ).order_by(Pregnancy.id).all()
        return [_event(r) for r in rows]

    def for_parents(self, person_ids: set[int]) -> list[BirthEventInfo]:
        if not person_ids:
            return []
        ids = list(person_ids)
        rows = self._session.query(Pregnancy).filter(
            or_(Pregnancy.mother_id.in_(ids), Pregnancy.father_id.in_(ids))
        ).order_by(Pregnancy.id).all()
        return [_event(r) for r in rows]

    def cleanup_orphans(self) -> int:
        """Delete events left without any parent (after a parent's deletion)."""
        n = self._session.query(Pregnancy).filter(
            Pregnancy.mother_id.is_(None), Pregnancy.father_id.is_(None)
        ).delete(synchronize_session="fetch")
        self._session.flush()
        return n


# ---------------------------------------------------------------------------
# Twins
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TwinSetInfo:
    id: int
    kind: str
    members: tuple[int, ...]


def _parents(session: Session, pid: int) -> set[int]:
    return {a for (a,) in session.query(Relationship.person_a_id).filter(
        Relationship.relationship_type == "ParentChild", Relationship.person_b_id == pid)}


class TwinService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def set_of(self, pid: int) -> Optional[TwinSetInfo]:
        m = self._session.query(TwinMember).filter(TwinMember.person_id == pid).first()
        return self._info(m.twin_set_id) if m else None

    def _info(self, set_id: int) -> Optional[TwinSetInfo]:
        ts = self._session.get(TwinSet, set_id)
        if ts is None:
            return None
        members = tuple(sorted(p for (p,) in self._session.query(TwinMember.person_id).filter(
            TwinMember.twin_set_id == set_id)))
        return TwinSetInfo(ts.id, ts.kind, members)

    def share_parent(self, members: Iterable[int]) -> bool:
        sets = [_parents(self._session, p) for p in members]
        return bool(sets) and bool(set.intersection(*sets))

    def save(self, set_id: Optional[int], kind: str, members: Iterable[int]) -> TwinSetInfo:
        """Create / replace a set. Members are taken out of any other set."""
        members = sorted(set(members))
        if len(members) < 2:
            raise ValueError("A twin set needs at least two persons.")
        if kind not in TWIN_KINDS:
            raise ValueError(f"Unknown twin kind {kind!r}")
        ts = TwinSet(kind=kind) if set_id is None else self._session.get(TwinSet, set_id)
        if ts is None:
            raise ValueError(f"Twin set id={set_id} not found")
        ts.kind = kind
        if set_id is None:
            self._session.add(ts)
            self._session.flush()
        # Add first, then remove: the DB trigger deletes any set that drops
        # below two members, so this set must never pass through that state.
        current = {p for (p,) in self._session.query(TwinMember.person_id).filter(
            TwinMember.twin_set_id == ts.id)}
        moving = [p for p in members if p not in current]
        if moving:
            self._session.query(TwinMember).filter(
                TwinMember.person_id.in_(moving), TwinMember.twin_set_id != ts.id
            ).delete(synchronize_session="fetch")
            self._session.flush()
        for pid in moving:
            self._session.add(TwinMember(twin_set_id=ts.id, person_id=pid))
        self._session.flush()
        extra = current - set(members)
        if extra:
            self._session.query(TwinMember).filter(
                TwinMember.twin_set_id == ts.id, TwinMember.person_id.in_(list(extra))
            ).delete(synchronize_session="fetch")
            self._session.flush()
        self._session.expire_all()
        return self._info(ts.id)

    def delete(self, set_id: int) -> None:
        ts = self._session.get(TwinSet, set_id)
        if ts is not None:
            self._session.delete(ts)
            self._session.flush()

    def prune(self) -> int:
        """Delete sets with fewer than two members (e.g. after a person deletion)."""
        removed = 0
        for ts in self._session.query(TwinSet).all():
            n = self._session.query(TwinMember).filter(TwinMember.twin_set_id == ts.id).count()
            if n < 2:
                self._session.delete(ts)
                removed += 1
        self._session.flush()
        return removed

    def suggestion_for(self, pid: int) -> list[int]:
        """Siblings with exactly the same complete birth date, none in a set yet."""
        person = self._session.get(Person, pid)
        date = (person.birth_date or "").strip() if person else ""
        if not date or not any(ch.isdigit() for ch in date) or len(date) < 8:
            return []
        if self.set_of(pid) is not None:
            return []
        parents = _parents(self._session, pid)
        if not parents:
            return []
        sibs = {b for (b,) in self._session.query(Relationship.person_b_id).filter(
            Relationship.relationship_type == "ParentChild",
            Relationship.person_a_id.in_(list(parents)))} - {pid}
        out = []
        for sid in sorted(sibs):
            sib = self._session.get(Person, sid)
            if sib and (sib.birth_date or "").strip() == date and self.set_of(sid) is None:
                out.append(sid)
        return out

    def sets_among(self, person_ids: set[int]) -> dict[int, tuple[int, str]]:
        """``pid -> (set_id, kind)`` for persons in *person_ids*."""
        if not person_ids:
            return {}
        rows = (
            self._session.query(TwinMember.person_id, TwinSet.id, TwinSet.kind)
            .join(TwinSet, TwinSet.id == TwinMember.twin_set_id)
            .filter(TwinMember.person_id.in_(list(person_ids)))
            .all()
        )
        return {pid: (sid, kind) for pid, sid, kind in rows}


# ---------------------------------------------------------------------------
# Cultural backgrounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackgroundInfo:
    id: int
    name: str
    pattern: str
    color: str


class BackgroundService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def catalog(self) -> list[BackgroundInfo]:
        rows = self._session.query(CulturalBackground).order_by(
            CulturalBackground.sort_order, CulturalBackground.id
        ).all()
        return [BackgroundInfo(r.id, r.name, r.pattern, r.color) for r in rows]

    def save(self, bg_id: Optional[int], name: str, pattern: str, color: str) -> BackgroundInfo:
        name = (name or "").strip()
        if not name:
            raise ValueError("Empty background name.")
        if pattern not in BACKGROUND_PATTERNS:
            raise ValueError(f"Unknown pattern {pattern!r}")
        clash = self._session.query(CulturalBackground).filter(
            CulturalBackground.name == name, CulturalBackground.id != (bg_id or -1)
        ).first()
        if clash is not None:
            raise ValueError(f"A background named {name!r} already exists.")
        row = CulturalBackground() if bg_id is None else self._session.get(CulturalBackground, bg_id)
        if row is None:
            raise ValueError(f"Background id={bg_id} not found")
        row.name, row.pattern, row.color = name, pattern, color
        if bg_id is None:
            row.sort_order = self._session.query(CulturalBackground).count()
            self._session.add(row)
        self._session.flush()
        return BackgroundInfo(row.id, row.name, row.pattern, row.color)

    def delete(self, bg_id: int) -> None:
        used = self._session.query(PersonBackground).filter(
            PersonBackground.background_id == bg_id).count()
        if used:
            raise ValueError(f"The background is assigned to {used} person(s).")
        row = self._session.get(CulturalBackground, bg_id)
        if row is not None:
            self._session.delete(row)
            self._session.flush()

    def person_backgrounds(self, pid: int) -> list[int]:
        return [b for (b,) in self._session.query(PersonBackground.background_id).filter(
            PersonBackground.person_id == pid).order_by(PersonBackground.sort_order)]

    def set_person_backgrounds(self, pid: int, background_ids: Iterable[int]) -> None:
        self._session.query(PersonBackground).filter(
            PersonBackground.person_id == pid).delete(synchronize_session="fetch")
        seen = set()
        for i, bid in enumerate(background_ids):
            if bid in seen or self._session.get(CulturalBackground, bid) is None:
                continue
            seen.add(bid)
            self._session.add(PersonBackground(person_id=pid, background_id=bid, sort_order=i))
        self._session.flush()

    def for_persons(self, person_ids: set[int]) -> dict[int, tuple]:
        """``pid -> ((background_id, name, pattern, colour), ...)`` in order."""
        if not person_ids:
            return {}
        rows = (
            self._session.query(PersonBackground.person_id, CulturalBackground.id,
                                CulturalBackground.name, CulturalBackground.pattern,
                                CulturalBackground.color)
            .join(CulturalBackground, CulturalBackground.id == PersonBackground.background_id)
            .filter(PersonBackground.person_id.in_(list(person_ids)))
            .order_by(PersonBackground.person_id, PersonBackground.sort_order)
            .all()
        )
        out: dict[int, list] = {}
        for pid, bid, name, pattern, color in rows:
            out.setdefault(pid, []).append((bid, name, pattern, color))
        return {k: tuple(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Households
# ---------------------------------------------------------------------------

HOUSEHOLD_COLORS = ("#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#8c564b", "#17becf")


@dataclass(frozen=True)
class HouseholdInfo:
    id: int
    name: Optional[str]
    place_id: Optional[int]
    start_date: Optional[str]
    end_date: Optional[str]
    color: str
    note: Optional[str]
    members: tuple[tuple[int, Optional[str], Optional[str]], ...]  # (pid, start, end)


class HouseholdService:
    def __init__(self, session: Session) -> None:
        self._session = session

    def _info(self, h: Household) -> HouseholdInfo:
        members = tuple(
            (m.person_id, m.start_date, m.end_date)
            for m in self._session.query(HouseholdMember).filter(
                HouseholdMember.household_id == h.id).order_by(HouseholdMember.person_id)
        )
        color = h.color or HOUSEHOLD_COLORS[(h.id - 1) % len(HOUSEHOLD_COLORS)]
        return HouseholdInfo(h.id, h.name, h.place_id, h.start_date, h.end_date, color, h.note,
                             members)

    def save(self, hh_id: Optional[int], *, name=None, place_id=None, start_date=None,
             end_date=None, color=None, note=None, members=()) -> HouseholdInfo:
        row = Household() if hh_id is None else self._session.get(Household, hh_id)
        if row is None:
            raise ValueError(f"Household id={hh_id} not found")
        row.name, row.place_id = _clean(name), place_id
        row.start_date, row.end_date = _clean(start_date), _clean(end_date)
        row.color, row.note = (color or None), _clean(note)
        if hh_id is None:
            self._session.add(row)
            self._session.flush()
        self._session.query(HouseholdMember).filter(
            HouseholdMember.household_id == row.id).delete(synchronize_session="fetch")
        seen = set()
        for pid, start, end in members:
            if pid in seen or self._session.get(Person, pid) is None:
                continue
            seen.add(pid)
            self._session.add(HouseholdMember(household_id=row.id, person_id=pid,
                                              start_date=_clean(start), end_date=_clean(end)))
        self._session.flush()
        return self._info(row)

    def delete(self, hh_id: int) -> None:
        row = self._session.get(Household, hh_id)
        if row is not None:
            self._session.delete(row)
            self._session.flush()

    def for_person(self, pid: int) -> list[HouseholdInfo]:
        ids = [h for (h,) in self._session.query(HouseholdMember.household_id).filter(
            HouseholdMember.person_id == pid)]
        rows = self._session.query(Household).filter(Household.id.in_(ids)).order_by(Household.id)
        return [self._info(h) for h in rows]

    def touching(self, person_ids: set[int]) -> list[HouseholdInfo]:
        if not person_ids:
            return []
        ids = {h for (h,) in self._session.query(HouseholdMember.household_id).filter(
            HouseholdMember.person_id.in_(list(person_ids)))}
        rows = self._session.query(Household).filter(Household.id.in_(list(ids))).order_by(
            Household.id)
        return [self._info(h) for h in rows]


def members_in_year(info: HouseholdInfo, year: Optional[int]) -> list[int]:
    """Members valid in *year* (household and membership periods both)."""
    from app.services.tree_view_service import valid_in_year

    if not valid_in_year(info.start_date, info.end_date, year):
        return []
    return [pid for pid, s, e in info.members if valid_in_year(s, e, year)]

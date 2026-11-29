"""Per-person marriage order (add-genogram-style).

The same spouse relationship can be one partner's first marriage and the
other's second, so the order is resolved for one person at a time.

Priority for each of the person's spouse links:

1. the manual order stored for that person (``order_a`` / ``order_b``);
2. otherwise the start date of the relationship (undated after dated);
3. otherwise the spouse number ``n`` of a family code ``<person code>Hn``
   carried by the spouse;
4. otherwise the spouse id (stable fallback).

Manual values claim their slot first; derived links fill the remaining
slots in derived order. Pure functions — no database or Qt access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from app.utils.fuzzy_date import FuzzyDate


@dataclass(frozen=True)
class SpouseLink:
    """One spouse relationship seen from the person being ordered."""

    spouse_id: int
    start_date: Optional[str] = None
    manual_order: Optional[int] = None
    spouse_codes: Optional[str] = None  # spouse's family_code (may be "A,B")


@dataclass(frozen=True)
class OrderInfo:
    order: int        # effective 1-based order
    is_manual: bool   # True when it comes from the stored manual value
    derived: int      # the order the link would get without its manual value


def _split_codes(codes: Optional[str]) -> list[str]:
    return [c.strip() for c in (codes or "").split(",") if c.strip()]


def code_spouse_index(person_codes: Optional[str], spouse_codes: Optional[str]) -> Optional[int]:
    """``n`` when a spouse code is ``<one of person's codes>Hn``, else ``None``."""
    mine = {c.upper() for c in _split_codes(person_codes)}
    if not mine:
        return None
    from app.services.family_service import FamilyService, parse_family_code

    for code in _split_codes(spouse_codes):
        info = parse_family_code(code)
        if info is None or not info.spouse_of_code or info.spouse_of_code.upper() not in mine:
            continue
        n = FamilyService._numbered_spouse_index(code)
        if n:
            return n
    return None


def _derived_key(person_codes: Optional[str], link: SpouseLink) -> tuple:
    date_key = FuzzyDate.parse(link.start_date).sort_key if (link.start_date or "").strip() else float("inf")
    code_n = code_spouse_index(person_codes, link.spouse_codes)
    return (date_key, code_n if code_n is not None else float("inf"), link.spouse_id)


def _assign(person_codes: Optional[str], links: Sequence[SpouseLink], use_manual: bool) -> dict[int, int]:
    derived = sorted(links, key=lambda lk: _derived_key(person_codes, lk))
    n = len(derived)
    slots: list[Optional[int]] = [None] * n
    manual = []
    if use_manual:
        manual = sorted(
            (lk for lk in derived if lk.manual_order and lk.manual_order > 0),
            key=lambda lk: (lk.manual_order, lk.spouse_id),
        )
    placed: set[int] = set()
    for lk in manual:
        want = min(lk.manual_order, n) - 1
        idx = next((i for i in range(want, n) if slots[i] is None), None)
        if idx is None:
            idx = next(i for i in range(n) if slots[i] is None)
        slots[idx] = lk.spouse_id
        placed.add(lk.spouse_id)
    rest = iter(lk.spouse_id for lk in derived if lk.spouse_id not in placed)
    for i in range(n):
        if slots[i] is None:
            slots[i] = next(rest)
    return {sid: i + 1 for i, sid in enumerate(slots)}


def resolve_order_info(
    person_codes: Optional[str], links: Iterable[SpouseLink]
) -> dict[int, OrderInfo]:
    """``spouse_id -> OrderInfo`` for all of one person's spouse links."""
    links = list(links)
    if not links:
        return {}
    effective = _assign(person_codes, links, use_manual=True)
    out: dict[int, OrderInfo] = {}
    for lk in links:
        is_manual = bool(lk.manual_order and lk.manual_order > 0)
        if is_manual:
            others = [x for x in links if x.spouse_id != lk.spouse_id]
            without = _assign(person_codes, [*others, SpouseLink(lk.spouse_id, lk.start_date, None, lk.spouse_codes)], True)
            derived = without[lk.spouse_id]
        else:
            derived = effective[lk.spouse_id]
        out[lk.spouse_id] = OrderInfo(effective[lk.spouse_id], is_manual, derived)
    return out


def resolve_spouse_order(person_codes: Optional[str], links: Iterable[SpouseLink]) -> list[int]:
    """The person's spouse ids, first marriage first."""
    info = resolve_order_info(person_codes, links)
    return sorted(info, key=lambda sid: info[sid].order)

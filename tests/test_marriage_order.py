"""Per-person marriage order resolution (add-genogram-style)."""

from __future__ import annotations

from app.services.marriage_order import (
    SpouseLink,
    code_spouse_index,
    resolve_order_info,
    resolve_spouse_order,
)


def test_by_start_date():
    links = [SpouseLink(1, "1960"), SpouseLink(2, "1948")]
    assert resolve_spouse_order(None, links) == [2, 1]


def test_undated_after_dated():
    links = [SpouseLink(1, None), SpouseLink(2, "1970"), SpouseLink(3, "1950.05.01")]
    assert resolve_spouse_order(None, links) == [3, 2, 1]


def test_by_family_code_when_no_dates():
    links = [SpouseLink(10, spouse_codes="G1H2"), SpouseLink(11, spouse_codes="G1H1")]
    assert code_spouse_index("G1", "G1H2") == 2
    assert code_spouse_index("G2", "G1H2") is None
    assert resolve_spouse_order("G1", links) == [11, 10]


def test_date_beats_code():
    links = [SpouseLink(10, "1950", spouse_codes="G1H2"), SpouseLink(11, "1960", spouse_codes="G1H1")]
    assert resolve_spouse_order("G1", links) == [10, 11]


def test_id_fallback():
    assert resolve_spouse_order(None, [SpouseLink(5), SpouseLink(3)]) == [3, 5]


def test_manual_wins():
    links = [SpouseLink(1, "1948", manual_order=2), SpouseLink(2, "1960")]
    info = resolve_order_info(None, links)
    assert info[1].order == 2 and info[1].is_manual and info[1].derived == 1
    assert info[2].order == 1 and not info[2].is_manual


def test_partners_have_independent_orders():
    # Anna: this marriage (with Béla, id 2) is her second; Béla: his first.
    anna = [SpouseLink(9, "1940"), SpouseLink(2, "1955")]
    bela = [SpouseLink(1, "1955"), SpouseLink(7, "1970")]
    assert resolve_order_info(None, anna)[2].order == 2
    assert resolve_order_info(None, bela)[1].order == 1


def test_manual_clash_takes_next_free_slot():
    links = [SpouseLink(1, manual_order=1), SpouseLink(2, manual_order=1), SpouseLink(3)]
    assert resolve_spouse_order(None, links) == [1, 2, 3]


def test_empty():
    assert resolve_spouse_order("C1", []) == []

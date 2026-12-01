"""Tests for the shared family-tree placement (#151: children overlapping)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.services.family_tree_layout import compute_layout
from app.services.family_tree_service import assign_generations

BOX_W, GAP = 100.0, 20.0


@dataclass
class N:
    person_id: int
    generation: int
    name: str = ""
    parent_ids: tuple = ()
    spouse_ids: tuple = ()
    birth_date: Optional[str] = None


@dataclass
class Family:
    nodes: dict = field(default_factory=dict)

    def add(self, pid, gen, parents=(), spouses=(), name=None):
        self.nodes[pid] = N(pid, gen, name or str(pid), tuple(parents), tuple(spouses))

    def marry(self, a, b):
        self.nodes[a].spouse_ids += (b,)
        self.nodes[b].spouse_ids += (a,)


def _two_families() -> Family:
    """Two top couples, each with four children; one child of each marries."""
    f = Family()
    f.add(1, 0); f.add(2, 0); f.marry(1, 2)
    f.add(3, 0); f.add(4, 0); f.marry(3, 4)
    for pid in (10, 11, 12, 13):
        f.add(pid, 1, parents=(1, 2))
    for pid in (20, 21, 22, 23):
        f.add(pid, 1, parents=(3, 4))
    f.marry(13, 20)
    for pid in (30, 31, 32):
        f.add(pid, 2, parents=(13, 20))
    f.add(40, 2, parents=(10,))
    return f


def _centre(pos, pid):
    return pos[pid][0] + BOX_W / 2


def test_no_boxes_overlap_in_a_row():
    pos = compute_layout(_two_families().nodes.values(), box_w=BOX_W, gap=GAP)
    rows = {}
    for pid, (x, band) in pos.items():
        rows.setdefault(band, []).append(x)
    for xs in rows.values():
        xs.sort()
        for a, b in zip(xs, xs[1:]):
            assert b - a >= BOX_W + GAP - 1e-6


def test_siblings_are_contiguous_and_under_their_parents():
    f = _two_families()
    pos = compute_layout(f.nodes.values(), box_w=BOX_W, gap=GAP)
    row1 = sorted((p for p, (_, b) in pos.items() if b == 1), key=lambda p: pos[p][0])
    left_family = [p for p in row1 if p in (10, 11, 12, 13)]
    right_family = [p for p in row1 if p in (20, 21, 22, 23)]
    # Each sibling set is one contiguous run, not interleaved with the other.
    assert row1 == left_family + right_family or row1 == right_family + left_family
    # The married siblings sit next to each other between the two families.
    assert abs(row1.index(13) - row1.index(20)) == 1
    # Parents' midpoint lies within the span of their children.
    for (a, b), kids in (((1, 2), left_family), ((3, 4), right_family)):
        mid = (_centre(pos, a) + _centre(pos, b)) / 2
        assert min(_centre(pos, k) for k in kids) <= mid <= max(_centre(pos, k) for k in kids)


def test_couple_children_centred_below_the_couple():
    f = _two_families()
    pos = compute_layout(f.nodes.values(), box_w=BOX_W, gap=GAP)
    couple_mid = (_centre(pos, 13) + _centre(pos, 20)) / 2
    kids_mid = sum(_centre(pos, k) for k in (30, 31, 32)) / 3
    assert abs(couple_mid - kids_mid) < BOX_W


def test_unrelated_branches_do_not_interleave():
    f = _two_families()
    f.add(100, 0); f.add(101, 1, parents=(100,)); f.add(102, 1, parents=(100,))
    pos = compute_layout(f.nodes.values(), box_w=BOX_W, gap=GAP)
    other = {100, 101, 102}
    main_xs = [x for p, (x, _) in pos.items() if p not in other]
    other_xs = [x for p, (x, _) in pos.items() if p in other]
    assert min(other_xs) > max(main_xs) or max(other_xs) < min(main_xs)


def test_married_in_spouse_parents_sit_directly_above():
    """A spouse's parents are pulled down next to their child's band."""
    parents = {2: {1}, 3: {2}, 5: {4}}
    spouses = {3: {5}, 5: {3}}
    #   1           grandparent
    #   2           parent
    #   3 == 5      couple; 5's own parent is 4 (no further ancestors)
    gen = assign_generations({1, 2, 3, 4, 5}, parents, spouses)
    assert gen[3] == gen[5] == 2
    assert gen[4] == 1  # not left floating in the top band


def test_married_in_spouse_parents_take_siblings_along():
    """#194: a married-in spouse's sibling must not hold their parents up."""
    #   1                 great-grandparent
    #   2                 grandparent
    #   3                 parent
    #   4 == 7            couple; 7's parents 5 == 6, 7's sibling 8
    parents = {2: {1}, 3: {2}, 4: {3}, 7: {5, 6}, 8: {5, 6}}
    spouses = {4: {7}, 7: {4}, 5: {6}, 6: {5}}
    gen = assign_generations(set(range(1, 9)), parents, spouses)
    assert gen[4] == gen[7] == gen[8] == 3
    assert gen[5] == gen[6] == 2
    assert gen[1] == 0


def test_married_in_spouse_parents_drag_sibling_family_down():
    """The sibling's own children move down with the sibling."""
    parents = {3: {9}, 4: {3}, 5: {4}, 6: {1, 2}, 7: {1, 2}, 8: {7}}
    spouses = {1: {2}, 2: {1}, 5: {6}, 6: {5}}
    #   9 -> 3 -> 4 -> 5 == 6 ; 6 and 7 are children of 1 == 2 ; 8 is 7's child
    gen = assign_generations({1, 2, 3, 4, 5, 6, 7, 8, 9}, parents, spouses)
    assert gen[5] == gen[6] == gen[7] == 3
    assert gen[1] == gen[2] == 2
    assert gen[8] == 4


# --- friend satellites (add-family-tree-friend-lines) ------------------------


def _friends_family():
    f = Family()
    f.add(1, 0)
    f.add(2, 0)
    f.marry(1, 2)
    f.add(3, 1, parents=(1, 2))
    f.add(4, 1, parents=(1, 2))
    f.add(5, 1)
    f.marry(3, 5)
    return f


def test_satellites_off_gives_identical_positions():
    from app.services.family_tree_layout import place_satellites

    f = _friends_family()
    base = compute_layout(f.nodes.values(), box_w=100, gap=20)
    spouses = {p: n.spouse_ids for p, n in f.nodes.items()}
    assert place_satellites(base, {}, spouses, box_w=100, gap=20) == base


def test_satellite_sits_next_to_anchor_and_keeps_family_order():
    from app.services.family_tree_layout import place_satellites

    f = _friends_family()
    base = compute_layout(f.nodes.values(), box_w=100, gap=20)
    spouses = {p: n.spouse_ids for p, n in f.nodes.items()}
    pos = place_satellites({**base}, {9: 3, 10: 9}, spouses, box_w=100, gap=20)
    pos = {p: v for p, v in pos.items()}
    base_x = {p: base[p][0] for p in base}
    assert pos[9][1] == pos[3][1] == pos[10][1]
    # Adjacent to the anchor, on the side away from the spouse; chained after.
    assert abs(abs(pos[9][0] - pos[3][0]) - 120) < 1e-6
    assert (pos[9][0] - pos[3][0]) * (pos[5][0] - pos[3][0]) < 0
    assert abs(abs(pos[10][0] - pos[9][0]) - 120) < 1e-6
    # Family members keep their relative order in each row; only shifts by
    # whole inserted slots.
    for band in (0, 1):
        before = sorted((p for p in base if base[p][1] == band), key=lambda p: base[p][0])
        after = sorted((p for p in base if pos[p][1] == band), key=lambda p: pos[p][0])
        assert before == after
    for p in base:
        assert abs(((pos[p][0] - base_x[p]) / 120) - round((pos[p][0] - base_x[p]) / 120)) < 1e-6


def test_siblings_ordered_oldest_left_even_when_married():
    f = Family()
    f.add(1, 0); f.add(2, 0); f.marry(1, 2)
    births = {10: "1960", 11: "1950", 12: "1970", 13: "1955"}
    for pid, born in births.items():
        f.add(pid, 1, parents=(1, 2), name=f"z{pid}")
        f.nodes[pid].birth_date = born
    f.add(50, 1); f.marry(12, 50)  # youngest has an in-law spouse
    f.add(51, 1); f.marry(11, 51)  # oldest too
    f.add(60, 2, parents=(12, 50))
    pos = compute_layout(f.nodes.values(), box_w=BOX_W, gap=GAP)
    order = sorted(births, key=lambda p: pos[p][0])
    assert order == sorted(births, key=births.get)


def test_first_spouse_left_of_second():
    # P (1) married S2 (3) first and S1 (2) second: S2 must be left of S1.
    fam = Family()
    fam.add(1, 0, spouses=(2, 3))
    fam.add(2, 0, spouses=(1,))
    fam.add(3, 0, spouses=(1,))
    pos = compute_layout(fam.nodes.values(), box_w=BOX_W, gap=GAP, spouse_order={1: (3, 2)})
    assert pos[3][0] < pos[1][0] < pos[2][0]
    pos = compute_layout(fam.nodes.values(), box_w=BOX_W, gap=GAP, spouse_order={1: (2, 3)})
    assert pos[2][0] < pos[1][0] < pos[3][0]


def test_place_floating_free_spots_without_overlap():
    from app.services.family_tree_layout import _overlaps, place_floating

    # Anchor A between its spouse (left) and sibling (right), rows above/below.
    a = (200.0, 100.0, 100.0, 80.0)
    occupied = [a, (80.0, 100.0, 100.0, 80.0), (320.0, 100.0, 100.0, 80.0),
                (200.0, -20.0, 100.0, 80.0)]
    items = [(91, 1, 100.0, 80.0), (92, 1, 100.0, 80.0), (93, 1, 100.0, 80.0)]
    out = place_floating(items, {1: a}, occupied)
    assert set(out) == {91, 92, 93}
    rects = [(x, y, 100.0, 80.0) for x, y in out.values()]
    for i, r in enumerate(rects):
        assert not _overlaps(r, occupied + rects[:i] + rects[i + 1:], 0.0)
    # Nearest first: within two box sizes of the anchor.
    for x, y in out.values():
        assert abs(x - a[0]) <= 2 * 100 + 20 and abs(y - a[1]) <= 2 * 80 + 20

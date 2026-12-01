# Design: add-genogram-emotional-lines

## Context

See `proposal.md` for motivation and `specs/` for behaviour. Builds on
`add-genogram-style`:

- `widgets/family_tree/line_styles.py` — `LineSpec` catalog + `make_pen` /
  `add_decorations` (slashes, X, ?, tags, companion line). No zig-zag or arrow
  heads yet.
- `TreeRenderOptions` (Qt-free) passed to `FamilyTreeView.set_graph`; Tree
  Studio maps it from `TreeViewState` (`render_options_for`), Face-Local from
  `QSettings` (`panels/family_tree_genogram.py`).
- Friends today: `family_tree_service.friend_links()` derives anchor → friends
  from codes; `tree_view_service.apply_friends()` fills `graph.friend_edges`
  and `satellites` (friend boxes beside their first visible anchor);
  `connectors._draw_friend_lines` draws dashed lines. Modes off / all /
  selected (`TreeViewState.friend_mode`, `friend_anchors`).
- Tree Studio drop menu: `tree_studio/dnd.py` (`RELATIONS`, `_ask_relation`,
  `create_relationship`).
- Change log: `change_watch_service.register_watched_table(table, kind)`.

## Goals / Non-Goals

**Goals:** two independent link tables; one drawing path for all 40 types
through the catalog; acquaintances reuse today's friend placement; shared
`at_year` filter that (8) reuses.

**Non-Goals:** emotional links influencing layout or generations; automatic
suggestion of links from photos; hand-routing or bending already drawn lines
(dragging *creates* links, see D10).

## Decisions

### D1. Two tables, not rows in `relationships`

`emotional_links(id, person_a_id, person_b_id, subtype, start_date, end_date,
note, created_at, updated_at)` and `acquaintance_links(id, person_a_id,
person_b_id, context_code NULL, start_date, end_date, note, ...)`, both with
`ON DELETE CASCADE` FKs and an `a != b` check. `relationships` has a
`(type, a, b)` unique key, which would allow one emotional row per pair and
mix unrelated data into family queries.

- Emotional: directed types keep `a → b` as entered; undirected types are
  stored with `a < b` so the same link is not duplicated. Uniqueness is not
  enforced (periods may repeat a type).
- Acquaintance: stored `a < b`; unique `(a, b, context_code, start_date)`
  so the same context without a period is not stored twice.
- `acquaintance_contexts(code PK, name_en, name_hu, sort_order, is_builtin)`
  seeded with `friend, colleague, classmate, comrade, neighbour, other`.
  User contexts get a generated code (`u_<n>`).

*Alternative:* one generic `person_links` table with a `layer` column — saves a
table but every query and constraint would need the layer, and the two
layers have different keys and semantics.

### D2. Emotional catalog in `line_styles.py`

`EMOTIONAL_LINES: dict[code, EmotionalSpec]` where `EmotionalSpec` =
`LineSpec` + `group` + `directed`. `LineSpec` gains `lines` (1–3 parallel),
`zigzag` (None | "open" | "filled" | "dense"), `arrow` (None | "open" |
"filled" | "double") and new middle marks (`circle`, `double_circle`,
`circles`, `diamond`, `boxed_x`, `bars`). The painter builds one
`QPainterPath` per line (zig-zag by sampling the segment), then arrows and
marks — the existing couple/parent specs keep working unchanged.

Catalog (code → group, directed):

| Group | Codes |
|---|---|
| standard | connected, close, fused, distant, hostile, close_hostile, emotional_abuse→, physical_abuse→, sexual_abuse→, focused_on→, focused_on_negatively→, caretaker→, cutoff, cutoff_repaired |
| extended | indifferent, never_met |
| positive | harmony, friendship, love, in_love, attachment, limerence→ |
| hostility | conflict, hatred, distrust, distant_hostile, fused_conflict, fused_hostile, violence, distant_violent, close_violent, fused_violent |
| abuse | abuse→, physical_neglect→, emotional_neglect→, manipulative→, controlling→ |
| attention | jealous→, admirer→, influence→ |

Colours follow the legend PDF (blue standard, green positive, red hostile,
grey extended); exact values live in `style.py`.

### D3. Overlay drawing

`connectors._draw_emotional_lines(graph, positions)` after the family lines,
z above them, items kept in `self._emotional_items`, excluded from the
selection recolouring. It runs in both render styles: endpoints come from
`positions` + `BOX_W` / `_box_h`, which already describe a box or a symbol
depending on the style. Endpoints: centres of the two symbols/boxes, clipped
to their outlines. The k-th link of a pair gets a quadratic curve with
offset `(k - (n-1)/2) * 14 px` so parallel links stay apart.

### D4. Graph data and filtering are Qt-free

`FamilyTreeGraph.emotional: list[EmotionalEdge(a, b, subtype, start, end)]`
and `acquaintances: dict[(a, b), list[AcqContext]]` are loaded in
`family_tree_genogram.py` (one query each, only for persons in the graph
plus acquaintances one step out). Filtering lives in `tree_view_service`:
`emotional_filter(state) -> set[codes] | None` and
`valid_in_year(start, end, year)` using `FuzzyDate` bounds (unknown =
open). The view draws whatever edges it receives.

### D5. Acquaintances reuse the friend pipeline

`apply_friends` becomes `apply_acquaintances`: the anchor → friends map is the
union of code-derived links (`friend_links`) and explicit links (both
directions, since links are symmetric). Hiding and the off / all / selected
modes stay as specified for friends; `graph.friend_edges` gets one edge per
pair. The tooltip text is built from `graph.acquaintances`. Placement changes
(D11).

### D10. Drag to connect

`interaction.py` (shared view): on left-press over a person (`_pid_at`) the
view switches `dragMode` to `NoDrag` for this gesture and, once the pointer
moved more than `QApplication.startDragDistance()`, draws a dashed rubber
line (scene item, z top) from the person's centre to the pointer; the target
under the pointer is highlighted. A press-and-release without movement is
still a click (selection unchanged). On release over another person the view
emits `link_requested(source_pid, target_pid, global_pos)`; Escape or a
release elsewhere cancels. Press on empty space keeps `ScrollHandDrag`
panning. Both apps connect the signal to one shared handler
(`ui/widgets/family_tree/link_menu.py`): a menu with "Emotional link…"
(opens the type picker of D7 pre-filled with A→B), "Acquaintance…" (the D8
dialog) and parent / child / spouse / sibling (the same writes as Tree
Studio's `create_relationship`, moved to a shared helper so Face-Local uses
it too). After a write the app redraws as after any relationship edit.

*Alternative:* a modifier key (Shift+drag) — rejected as less discoverable;
press-on-person already means nothing for dragging today because panning
from a box is rarely intended.

### D11. Free placement of friends around the anchor

`place_satellites` (which inserted friends into the row and shifted family
boxes) is replaced for friends by `place_floating(anchor_rects, occupied,
size)` in `family_tree_layout.py`, run **after** the family layout and the
row heights are final, so family positions never change. For each friend
(in anchor order) it tries candidate rectangles of the friend's size on
rings around its first visible anchor — right, left, above, below, then the
diagonals, at growing distance in steps of half a box — and takes the first
one that intersects no occupied rectangle (all boxes / symbols with their
label blocks, badges, pet strips, other placed friends, plus a 6 px margin).
Candidates may lie between rows or beyond the chart edge; the scene rect
grows to include them. Friend boxes are drawn with the normal box / symbol
renderer; their lines are straight dashed segments clipped to both outlines.
A friend shared by several anchors is placed once near the first anchor.
`place_satellites` stays for pets only.

### D6. View state

`TreeViewState` gains `emotional_mode: "off" | "all" | "filter"`,
`emotional_filter: set[str]` (group names or type codes) and
`at_year: Optional[int]`; JSON keys `emotionalMode`, `emotionalFilter`,
`atYear`, defaults when missing. `TreeRenderOptions` gains the same three
fields. Face-Local stores them under `family_tree/emotional_*` and
`family_tree/at_year`.

### D7. Editors

New `dialogs/person_links_dialog.py`: two tabs (Emotional / Acquaintances)
listing the person's links; add / edit / delete. The emotional type picker
is a grouped `QComboBox` whose item icons are 60×14 pixmaps rendered from the
catalog (same painter). Opened from both apps' person context menu and from
a button in `FamilyTreeEditorDialog`. Context management (add / rename /
delete own contexts) is a small section in the Acquaintances tab.

### D8. Creating acquaintances from the tree

`RELATIONS` gains `acquaintance`; Face-Local's context menu gains "Add
acquaintance" (person picker). Both open `AcquaintanceDialog(anchor, other)`:
context combo + period + "Also add family code `<anchor code><friend
letter>`" checkbox (hidden when the anchor has no code; uses the active
scheme's `friend_letter`). The code is appended with `,` to the existing
`family_code` through `PersonService.update_person` so derived links are
regenerated as usual.

### D9. Change log

Register `emotional_links` and `acquaintance_links` with kind
`"relationship"` so existing refresh paths react without new kinds.

## Risks / Trade-offs

- [Press-and-drag on a box no longer pans] → panning from empty space and
  the scroll bars / wheel still work; a click without movement still
  selects; covered by an interaction test.
- [Free placement search on large charts] → occupied rectangles in a uniform
  grid index; candidates limited to 12 rings; a friend that finds no spot
  falls back to below the anchor's row strip.
- [Friends far from a crowded anchor] → nearest free spot first, so they move
  out only as far as needed; the dashed line keeps the link visible.
- [40 types × multiple links can clutter the chart] → default off, group /
  type filter and year filter; curves separate parallel links.
- [Zig-zag rendering cost on large trees] → lines are drawn only between
  visible persons and only when enabled; paths are built once per redraw.
- [Code checkbox writes a code the user did not type] → the checkbox shows
  the exact code, is unticked by default, and the normal soft code
  validation still runs.
- [Hungarian/English names of 40 types need care] → names taken from the
  legend's Hungarian edition; reviewed in the string test that checks every
  catalog code has both languages.

## Migration Plan

`create_all` + defensive `CREATE TABLE IF NOT EXISTS` for the three tables;
seed built-in contexts idempotently. No change to existing rows; friend links
keep working from codes. Rollback: older versions ignore the new tables.

## Decisions taken during implementation

- New tables live in `app/db/genogram_models.py` (imported at the end of
  `models.py`), because `models.py` is already over 2000 lines. `create_all`
  creates them; built-in contexts are seeded by `_seed_genogram_catalogs` in
  `init_db`. No extra `CREATE TABLE IF NOT EXISTS` was needed.
- User-defined acquaintance contexts have one name used for both languages
  (`name_en = name_hu`), with generated codes `u_<n>`. Built-ins cannot be
  renamed.
- The 40 emotional styles live in `widgets/family_tree/emotional_styles.py`
  (stroke layers along a sampled quadratic curve), not in `line_styles.py`:
  zig-zags and arrows along curves need a sampled path, while couple /
  parent lines stay straight `QGraphicsPathItem`s.
- `apply_friends` was kept and `apply_acquaintances` is an alias: explicit
  acquaintances are merged into `graph.friends` during the graph build
  (`merge_acquaintances`), so the modes, hiding and saved anchors work
  unchanged. Friend edges are de-duplicated per unordered pair.
- When dragging a line from A to B, **A is the acquaintance anchor**; the
  friend code offered is A's code + friend marker, written to B.
- When a person is dropped on the tree in Tree Studio as an acquaintance and
  friend mode is off, the view switches to "selected" with that anchor, so
  the new acquaintance is visible immediately.
- Emotional links are loaded on every graph build (one query), not only when
  shown; the cost is negligible next to the graph build.
- In Face-Local, the year filter is a spin box (0 = any) and the emotional
  filter reuses the Tree Studio filter dialog.

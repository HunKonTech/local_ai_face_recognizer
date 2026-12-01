# Design: add-genogram-family-context

## Context

See `proposal.md` and `specs/`. This change assumes the three earlier
genogram changes are applied:

- `add-genogram-style`: symbols (`node_symbol.py`), line-style catalog,
  `TreeRenderOptions`, pets drawn in a reserved row strip, layout via
  `compute_layout(box_w=column)`.
- `add-genogram-emotional-lines`: `TreeViewState.at_year` and
  `valid_in_year(start, end, year)`.
- `add-genogram-health-markings`: health fill layer inside symbols, legend
  section registry, `export_scene(... include_* )` redraw-and-restore pattern.

The `persons` table is shared with face recognition (person lists, clusters,
search), so non-born pregnancies must not be persons.

## Goals / Non-Goals

**Goals:** every remaining legend notation recordable and drawable; sensitive
layers off by default with an independent export switch for birth events;
the layout keeps working for large trees.

**Non-Goals:** automatic household detection from photo places (later idea in
the roadmap); built-in background meanings; medical detail on pregnancies.

## Decisions

### D1. Tables

- `pregnancies(id, mother_id NULL FK SET NULL, father_id NULL FK SET NULL,
  outcome CHECK in (pregnancy, miscarriage, abortion, stillbirth),
  event_date, sex, gestation_weeks INT, person_id NULL FK SET NULL, note,
  timestamps)`; a trigger-free service rule deletes an event left with no
  parent (spec).
- `twin_sets(id, kind CHECK in (fraternal, identical, unknown))`,
  `twin_members(twin_set_id FK CASCADE, person_id FK CASCADE UNIQUE, PK
  (twin_set_id, person_id))` — `UNIQUE(person_id)` enforces one set per
  person; the service deletes sets with fewer than two members.
- `cultural_backgrounds(id, name UNIQUE NOCASE, pattern CHECK in 9 codes,
  color, sort_order)`, `person_backgrounds(person_id FK CASCADE,
  background_id FK RESTRICT, sort_order, PK)`.
- `households(id, name, place_id NULL FK SET NULL, start_date, end_date,
  color, note)`, `household_members(household_id FK CASCADE, person_id FK
  CASCADE, start_date, end_date, PK)`.

All registered in the change log (`pregnancies` / `twin_*` /
`household*` as `relationship`, background tables as `person`).

### D2. Birth events in the layout as small synthetic nodes

`family_tree_genogram.attach_birth_events(session, graph)` adds
`graph.events: list[EventNode]` and, for layout, synthetic nodes with
negative ids (`-event_id`), the parents' child generation and `parent_ids`
= the event's parents; `birth_date` = `event_date` so the existing sibling
key orders them by date (undated last via the key's `"~"`). They take a
*narrow* column: `compute_layout` gains an optional per-node width
(`node_w: dict[id, float]`, default `box_w`) used in block widths — a small,
local change to the layout's offset arithmetic. Row heights ignore them.
Stillbirth events with `person_id` instead set a `half_size` flag on that
person's node and add no synthetic node.

*Alternative:* draw events as decorations under the couple line without
layout participation — they would overlap the children's drops.

### D3. Twins as a layout block

`graph.twins: dict[pid, TwinInfo(set_id, kind)]`. Layout: twins get an
identical sibling key (`min birth key of the set`, then set id), so they are
adjacent; the drawing (`connectors`) replaces the members' individual drops
with two (or more) slanted lines from one apex point on the bus, plus the
identical bar between the lines at 1/3 height, or a "?" for unknown.

### D4. Symbol layers

`node_symbol._add_symbol` order: (1) background patterns — `QBrush` with
custom texture per pattern (generated 12×12 tiles; Qt built-ins for
horizontal / vertical / diagonal / grid / dots), clipped to the symbol path,
split in vertical stripes; (2) health fill (7); (3) outline + identity
mark; (4) deceased marks; (5) index ring. Half-size stillbirth: the symbol
drawn at `SYMBOL / 2`, bottom-aligned, with X.

### D5. Household frames

`widgets/family_tree/household_frames.py`: for each household valid at
`at_year`, take visible members' rectangles; compute the bounding rounded
rectangle padded by 8 px; if it intersects any non-member's rectangle,
draw a dashed polyline through the members' centres (sorted by x) instead.
Drawn below boxes (z −6), one colour per household (user-chosen, default
from a 6-colour cycle).

### D6. Options and export

`TreeViewState` / `TreeRenderOptions` / Face-Local settings gain
`show_birth_events=False`, `show_twins=True`, `show_backgrounds=False`,
`show_households=False`. Twins default to on because they are not sensitive
and only change line geometry. `export_scene` gains
`include_birth_events=False` using the redraw-and-restore pattern from (7);
`export_document` never serialises any of the new tables (only the flags).

### D7. Editors

- `dialogs/birth_event_dialog.py`: outcome, parents (pre-filled from the
  couple), date, sex, weeks, linked person (stillbirth only), note. Entry
  points: couple details dialog ("Add birth event"), relationship editor list
  section.
- Twins: relationship editor gains "Twins…" (pick siblings + kind) and the
  same-birth-date suggestion banner.
- Backgrounds: person editor section (ordered chip list) + "Manage
  backgrounds…" catalog dialog (name, pattern preview, colour).
- Households: `dialogs/households_dialog.py` from the person context menu in
  both apps.

### D8. Legend

Register sections `birth_events`, `twins`, `backgrounds` (one entry per
background drawn, label = user name), `households` in the (7) legend registry.

## Risks / Trade-offs

- [Per-node width in `compute_layout` risks layout regressions] → default
  path unchanged when `node_w` is empty; existing layout tests plus new ones
  with events between siblings.
- [Household frames can still look busy] → off by default, year filter, the
  dashed fallback.
- [Pattern textures in SVG export] → Qt writes brush textures as embedded
  images in SVG; acceptable, verified in an export test.
- [Sensitive birth events shown on a shared screen] → off by default per
  view; export option separate and off.

## Migration Plan

New tables via `create_all` plus defensive `CREATE TABLE IF NOT EXISTS`. No
data changes. Rollback: older versions ignore the tables.

## Decisions taken during implementation

- **No per-node width in the layout (D2 changed).** `compute_layout` places
  siblings with a uniform step (isotonic placement around the parents);
  narrow columns would need a rewrite of that core. Birth events therefore
  take a normal sibling column but are drawn small, and they never raise the
  row height (the spec requirement). Task 3.1 was reworded accordingly.
- Synthetic event nodes (negative ids) exist only in the view's prepared copy
  of the graph (`_with_event_nodes`); they are never in `_node_items`, so they
  cannot be selected, edited or right-clicked as persons. The view keeps the
  unprepared graph (`_source_graph`) so exports can redraw without
  duplicating events.
- Clean-up rules are SQLite triggers created in `init_db`
  (`trg_pregnancy_orphan`, `trg_twin_prune`), so they hold on every person
  delete path (there are several services that delete persons).
  `TwinService.save` adds new members before removing old ones so a set
  never drops below two members mid-update.
- The four services live in one module, `services/family_context_service.py`.
- Twins in the tree are kept adjacent by a shared sibling sort key
  (`key_override` in `compute_layout`); twin child lines start from one apex
  on the sibling bus. A stillbirth linked to a person scales that person's
  symbol to half size (genogram style); in boxes style the person keeps the
  box (with the deceased cross when flagged).
- The twin suggestion banner in the relationship editor stores the set with
  kind "unknown"; the kind can be changed in "Twins…".
- Background patterns: Qt brush styles for six patterns, small generated
  textures for dots, waves and braid. In boxes style up to four swatches.
- Households: frame = rounded rectangle around the members' columns; if it
  would intersect any other person's column, a dashed connector through the
  members' centres is drawn instead.

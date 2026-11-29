# Proposal: add-genogram-style

## Why

The family tree is drawn only as photo boxes. Users who work with genograms
(family therapy, genealogy, McGoldrick–Gerson notation) need the standard
symbol language: shapes by gender, deceased crosses, an index person, and line
styles that say *what kind* of couple or parent–child bond a line is. The data
model cannot yet express these: a person without a known death date cannot be
marked deceased, every couple is drawn as married, every child as biological,
and multiple marriages are ordered by row id. This is step (5) of
`docs/genogram-roadmap.md` and the base that steps (6)–(8) (emotional lines,
health markings, birth events) build on.

## What Changes

- **Second render style.** A view can be drawn as `boxes` (today) or
  `genogram` (compact symbols with name and chosen fields below). Both styles
  live in the shared `app/ui/widgets/family_tree/` package and are available in
  the Face-Local tree tab and in Tree Studio, and both export to PNG/JPG/SVG.
- **Person attributes.**
  - `is_deceased` flag. A person counts as deceased when the flag is set *or*
    a death date is filled in; the editor shows the flag ticked and locked when
    a date exists. Deceased persons get an X (corner marks when the age at
    death is written in the symbol).
  - `gender_identity` from a fixed list (`trans_male`, `trans_female`,
    `nonbinary`, `intersex`, `other`). The binary `gender` stays and remains the
    default source of the symbol. Showing the identity on the symbol is a
    per-view option, **off by default**.
- **Index person.** A view has an index person (default: the root) that can be
  changed from the tree's context menu. Drawn with an outer ring (genogram) or
  a heavy frame (boxes).
- **Couple status (18 types)** on spouse relationships: dating, cohabiting,
  engaged, married, partnership, unknown, physical/legal separation, divorced,
  remarried, annulled, widowed, affair (+ separated / ended / married),
  one-night, rape. NULL = married (today's behaviour).
- **Parent–child kind (7 types)**: biological, adopted, foster, step,
  surrogate, sperm donor, egg donor. NULL = biological.
- **Marriage order per person.** Manual `order_a` / `order_b` on spouse
  relationships. When empty, the order is derived from the marriage start
  date, then from the family code `Hn` suffix. Earlier relationships are drawn
  to the left of later ones. The editor proposes the derived value.
- **Pets.** A new `pets` table whose primary key is a tagged object id
  (species, sex, birth and death date). The owner comes from the existing
  object–person links (`owner` / `family`). Pets are drawn as a dotted diamond
  joined to the owner by a dotted line; a per-view option, off by default.
  `tagged_objects` is not changed.
- Saved views and view JSON carry the new display options; the new `pets`
  table is recorded in the cross-process change log.

No breaking changes: every new column is nullable and NULL keeps today's
rendering.

## Capabilities

### New Capabilities
- `genogram-rendering`: the genogram render style — person symbols, deceased
  and index markers, couple and parent–child line styles, label block below the
  symbol, pets on the tree; shared by Face-Local and Tree Studio.
- `family-relationship-types`: couple status, parent–child kind and per-person
  marriage order on stored relationships, including how the order is derived
  and edited.
- `person-genogram-attributes`: the deceased flag and gender identity on a
  person, their derivation rules and editing.
- `pet-records`: marking a tagged object as a pet with its own data and its
  owners.

### Modified Capabilities
- `family-tree-views`: saved views and view JSON include render style, index
  person and the gender-identity / pet display options.
- `family-tree-image-export`: export works in both render styles.
- `external-change-notification`: writes to the `pets` table are recorded and
  detected like other family tables.

## Impact

- **DB** (`app/db/models.py`, `app/db/database.py` migrations): new columns on
  `persons` (`is_deceased`, `gender_identity`) and `relationships`
  (`couple_status`, `parent_kind`, `order_a`, `order_b`); new `pets` table.
- **Services**: `family_tree_service.py` (node/graph carry the new data,
  marriage-order resolution), `family_service.py` (writes),
  `tree_view_service.py` (`TreeViewState` fields + JSON), `object_service.py`
  (pet CRUD), `change_watch_service.py` (register `pets`),
  `family_code_interpreter.py` (read `Hn`), `family_tree_layout.py` (spouse
  order instead of id order).
- **UI**: `app/ui/widgets/family_tree/` (new `node_symbol.py`, line styles in
  `connectors.py`, index/deceased markers, pet satellites, export),
  `panels/family_tree_panel.py` (Face-Local style / option controls, stored in
  app settings), `app/tree_studio/` (view options), `dialogs/person_info_dialog.py`,
  `dialogs/family_tree_editor_dialog.py`, `dialogs/object_info_dialog.py`,
  i18n strings (EN + HU).
- **Out of scope** (later roadmap steps): emotional and acquaintance lines (6),
  health markings and legend (7), pregnancies, twins, cultural background and
  households (8).

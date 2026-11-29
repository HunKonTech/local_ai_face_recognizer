# Design: add-genogram-style

## Context

See `proposal.md` for motivation and `specs/` for the required behaviour.
Relevant current state:

- Both apps draw with `FamilyTreeView` (`app/ui/widgets/family_tree/`): a
  mixin package (`view` · `node_box` · `connectors` · `geometry` · `photos` ·
  `interaction` · `scene_export` · `style`). Boxes are fixed `BOX_W = 168`,
  height per generation row; layout comes from the Qt-free
  `services/family_tree_layout.compute_layout(box_w=…)`, where a person's
  spouses are currently ordered by id.
- The graph (`FamilyTreeGraph` / `FamilyTreeNode` in
  `services/family_tree_service.py`) is built with bulk queries (performance
  budgets from `improve-app-performance`). Couple data travels in
  `graph.marriages[(a, b)] = (start, end, place)`.
- **The two apps keep view options differently.** Tree Studio uses
  `TreeViewState` (saved views, JSON exchange, id `remap`). The Face-Local tree
  tab (`panels/family_tree_panel.py`) has no views; its toggles (e.g. friends)
  are `QSettings` keys.
- Friends already use a "satellite" placement (`place_satellites`) for nodes
  that sit beside an anchor without joining the family layout.
- Migrations: `_migrate_add_columns` (idempotent `ALTER TABLE … ADD COLUMN`)
  plus `Base.metadata.create_all` for new tables; SQLite foreign keys are on.
- Cross-process change log: `change_watch_service.register_watched_table`.

## Goals / Non-Goals

**Goals:**
- One rendering path for both apps: the apps only differ in where they store
  options.
- A data-driven line-style catalog that (6) can extend with emotional lines
  without new drawing code.
- No change to existing data or rendering when no new attribute is set.

**Non-Goals:**
- Emotional / acquaintance lines, health fills, legend box, pregnancies,
  twins, households (roadmap (6)–(8)).
- Showing non-pet objects on the tree.
- Changing how relationship descriptions use `gender`.

## Decisions

### D1. A shared `TreeRenderOptions` passed to the view

A small dataclass in `app/ui/widgets/family_tree/` (Qt-free fields):
`style: "boxes" | "genogram"`, `index_person_id: Optional[int]`,
`show_gender_identity: bool`, `show_pets: bool`. `FamilyTreeView.set_graph`
takes it (default = today's behaviour). Tree Studio builds it from
`TreeViewState`; Face-Local from `QSettings` keys
(`family_tree/style`, `…/index_person_id`, `…/show_gender_identity`,
`…/show_pets`).
*Alternative:* move Face-Local onto `TreeViewState` — larger change to a
panel that has no saved views; not needed for this step.

### D2. `TreeViewState` gets explicit fields, not `options` entries

New fields `style`, `index_person_id`, `show_gender_identity`, `show_pets`,
JSON keys `style`, `indexPersonId`, `showGenderIdentity`, `showPets`. Missing
keys load as defaults, so the JSON `format` version stays unchanged and old
files and saved views load. `index_person_id` joins `referenced_ids()` and
`remap()` so import matching and "person deleted" handling work like other
references.
*Alternative:* the free-form `options` dict — no typing, and it would not be
remapped on import.

### D3. Graph carries resolved data; the view does not query

`FamilyTreeNode` gains `is_deceased: bool` (effective: flag **or** non-blank
`death_date`) and `gender_identity`. `FamilyTreeGraph` gains:
- `couple_status: dict[(a, b), str]` (sorted pair),
- `parent_kind: dict[(parent, child), str]`,
- `spouse_order: dict[pid, tuple[int, ...]]` (spouses in effective order),
- `pets: dict[owner_pid, tuple[PetNode, ...]]`, filled only when requested.

All loaded in the existing bulk queries (one extra query for pets + owner
links). The view stays a pure renderer, and tests can build graphs by hand.

### D4. Marriage order is a pure function

`resolve_spouse_order(person, spouse_rels, codes, scheme) -> list[spouse_id]`
in a Qt-free module (`services/marriage_order.py`), priority per spec:
manual `order_a/order_b` → start date (parsed with the existing flexible
date helpers; undated last) → `Hn` from the spouse's family code relative to
the person's code (via `family_code_interpreter`) → id. The graph builder fills
`spouse_order`; `compute_layout` uses it instead of `sorted(...)` when
chaining a block, so earlier partners go left. The relationship editor calls
the same function to show "derived" values.
*Alternative:* store one `marriage_no` per relationship — wrong when the two
partners' counts differ (see spec).

### D5. Symbol renderer beside the box renderer

New mixin `node_symbol.py` (`_add_symbol(node, x, y)`) next to `node_box.py`;
`set_graph` picks by style. Node width comes from the style (symbol column
≈ 96 px vs `BOX_W`), passed to `compute_layout(box_w=…)`, so the layout code
is unchanged. Label block height per row reuses the existing per-row height
logic (`_row_h`). Symbols are `QPainterPath`s so SVG export keeps them as
vectors. Shapes for gender identity are chosen only when
`show_gender_identity` is on (spec).

### D6. Data-driven line styles

`line_styles.py` holds a catalog `code -> LineSpec(pattern, width, colour,
double: bool, slashes: int, reverse_slash: bool, mark: None|"x"|"?",
tag: None|"S"|"SD"|"ED", companion: Optional[LineSpec])`. One painter in
`connectors.py` turns a spec + a segment into path items (pattern via
`QPen` dash pattern; slashes / X / tag as small items at the segment middle).
Couple statuses and parent kinds are catalog entries; (6) adds emotional
codes to the same catalog. Colours live in `style.py` and get a dark-theme
check. Line styles apply in both render styles (spec).

### D7. Deceased and gender identity on `persons`

`is_deceased BOOLEAN NOT NULL DEFAULT 0`, `gender_identity VARCHAR(16) NULL`,
constants `GENDER_IDENTITIES` in `models.py` (like `OBJECT_ROLES`). Effective
deceased is computed in the service, never stored, so a later death date edit
cannot leave the two out of sync. The person editor ties the checkbox to the
death date field (ticked + disabled while non-blank).

### D8. Pets in their own table

`pets(object_id INTEGER PRIMARY KEY REFERENCES tagged_objects(id) ON DELETE
CASCADE, species VARCHAR(64), sex VARCHAR(8), birth_date VARCHAR(64),
death_date VARCHAR(64), created_at, updated_at)`. ORM: `TaggedObject.pet`
one-to-one, `cascade="all, delete-orphan"`. `object_service` gets
`get_pet / set_pet / clear_pet` and `merge_objects` moves pet data per spec.
Owners = `object_person_links` with role `owner` or `family`. On the tree,
pets are satellites of their first visible owner (reusing
`place_satellites`), with dotted lines to every visible owner.
*Alternative (rejected by the user):* a `kind` column on `tagged_objects`.

### D9. Change log

`register_watched_table("pets", "object", "object_id")`. A pet change
refreshes the tree like a person change. `object_person_links` stays
unwatched (see Risks).

## Risks / Trade-offs

- [Owner links are not in the change log, so a new owner set in the other app
  appears only after a manual refresh] → acceptable for now; registering
  `object_person_links` is a one-line follow-up if it bothers users.
- [Wrong derived marriage order from ambiguous dates like "1950-es évek"] →
  the editor always shows whether the order is derived and lets the user fix
  it manually.
- [Narrower symbol columns change the layout width; long names under symbols
  may overlap neighbours] → wrap labels to the column width, max 2 lines for
  the name; covered by a layout test.
- [Pink/red/grey line colours may be hard to read on the dark theme] → colours
  in `style.py` with theme variants; manual check in both themes.
- [Extra graph data costs build time] → loaded in the existing bulk queries;
  pets only when shown; verify with `scripts/bench_app.py`.

## Migration Plan

1. `_migrate_add_columns`: `persons.is_deceased` (`BOOLEAN NOT NULL DEFAULT
   0`), `persons.gender_identity`, `relationships.couple_status`,
   `relationships.parent_kind`, `relationships.order_a`,
   `relationships.order_b`.
2. `create_all` creates `pets` (plus a defensive `CREATE TABLE IF NOT EXISTS`
   like the object tables).
3. No data rewrite: NULL / 0 everywhere reproduces today's rendering.

Rollback: older app versions ignore the extra columns and table; nothing has to
be undone.

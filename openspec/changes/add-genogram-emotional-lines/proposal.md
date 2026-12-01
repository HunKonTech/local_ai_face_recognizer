# Proposal: add-genogram-emotional-lines

## Why

A genogram's emotional layer (close, conflicted, cut off, abusive, ...) cannot
be recorded today, and "friend" means only "a person linked by a `B` family
code". Users need to say *how* two people relate emotionally, track how that
changes over time, and say *where* two people know each other from (friend,
colleague, classmate, comrade, ...) — two different questions that the
current single friend line mixes up. This is step (6) of
`docs/genogram-roadmap.md`; it builds on `add-genogram-style` (line-style
catalog, render options).

## What Changes

- **Emotional links** between any two persons, stored separately from family
  relationships: one of the 40 emotional types of the genogram notation
  (6 groups: standard, extended, positive, hostility & violence, abuse &
  control, attention), optional start / end date, optional note. Several
  links per pair are allowed so changes over time can be recorded. Directed
  types (e.g. physical abuse, controlling) point from the first person to the
  person affected.
- **Acquaintance links** ("where do they know each other from"): a pair can
  have several contexts (friend, colleague, classmate, comrade-in-arms,
  neighbour, other — a fixed list the user can extend), each with an
  optional period. Friend links derived from family codes appear as
  acquaintances with an unspecified context; a code link and an explicit link
  for the same pair are drawn once.
- **Connecting on the tree**: Tree Studio's drop menu and Face-Local's
  context menu offer "acquaintance"; a checkbox asks whether to also add a
  friend family code (e.g. `C81B`) to the person.
- **Drawing**: emotional lines use the existing data-driven line-style
  catalog (colours, double/triple lines, zig-zags, arrows, middle marks), drawn
  above the family lines without changing the layout, in **both** render
  styles (boxes and genogram). Acquaintance lines replace today's friend lines
  (same dashed look, context shown on hover).
- **Drag to connect**: in both apps the user can drag a line from one person
  to another on the tree; on release a menu offers an emotional link (type
  picker), an acquaintance, or a family relationship (parent, child, spouse,
  sibling). Dragging on empty space still pans.
- **Free placement of friends**: a friend / acquaintance who is not otherwise
  on the chart is no longer inserted into the anchor's generation row (which
  shifted the family boxes). It is placed in the nearest free spot around the
  anchor — any side, any height — without covering any other box, and the
  family layout stays exactly as without friends.
- **Per-view options** in both apps: emotional lines off / on / filtered by
  group or type; acquaintance lines off / everyone / selected anchors (today's
  friend modes); an optional year filter (`at_year`) showing only links valid
  in that year.
- **Editors**: a per-person list of emotional and acquaintance links with a
  type picker that previews the line, the standard group first.

## Capabilities

### New Capabilities
- `genogram-emotional-links`: storing, editing, filtering and drawing
  emotional links between persons, including periods and direction.
- `acquaintance-links`: explicit acquaintance links with extensible
  contexts and their merge with family-code friend links.

### Modified Capabilities
- `family-tree-friend-links`: friend links become acquaintance links;
  display modes also cover explicit acquaintances; drop / context menu can
  create them and optionally write the friend code; **placement of friends
  changes** from "beside the anchor in its generation row" to "free spot
  around the anchor, never covering another box, layout unchanged".
- `family-tree-views`: views save the emotional-line filter, the
  acquaintance mode and the year filter.
- `external-change-notification`: writes to emotional and acquaintance links
  are recorded like other family tables.

## Impact

- **DB**: new tables `emotional_links`, `acquaintance_contexts` (seeded with 6
  built-ins), `acquaintance_links`; registered in the change log.
- **Services**: new `emotional_link_service.py`, `acquaintance_service.py`;
  `tree_view_service.py` (`apply_friends` → acquaintance merge, new state
  fields, year filter); `family_tree_service.py` / `family_tree_genogram.py`
  (graph carries links); `family_service.py` (friend code suggestion).
- **UI**: `widgets/family_tree/line_styles.py` (emotional catalog, zig-zag and
  arrow painters), `connectors.py` (overlay lines), new dialog
  `dialogs/person_links_dialog.py`; `tree_studio/dnd.py`, `genogram.py`;
  `panels/family_tree_genogram.py`; i18n EN + HU for 40 types and contexts.
- **Depends on** `add-genogram-style`. Out of scope: health markings (7),
  birth events / twins / background / households (8) — except the shared
  `at_year` field, introduced here and reused by (8).

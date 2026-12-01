# Tasks

## 1. Data model

- [x] 1.1 Add `EmotionalLink`, `AcquaintanceContext`, `AcquaintanceLink` models, `EMOTIONAL_TYPES` (code → group, directed) constants, defensive table creation and idempotent seeding of the 6 built-in contexts; verify in a new `tests/test_genogram_links_model.py` that an old DB gains the tables, seeding runs twice without duplicates, and deleting a person cascades.
- [x] 1.2 Register both link tables in `change_watch_service` with kind `relationship`; verify in `tests/test_change_watch_service.py` that an emotional-link insert writes a change entry.

## 2. Services

- [x] 2.1 Write `services/emotional_link_service.py` (add / update / delete / list for person, self-link rejected, undirected types stored `a < b`); verify with unit tests including two periods of one pair.
- [x] 2.2 Write `services/acquaintance_service.py` (contexts CRUD with built-in and in-use protection, links CRUD with the duplicate rule, friend-code suggestion from the anchor's code and the scheme's friend letter); verify with unit tests for each rule.
- [x] 2.3 Load `graph.emotional` and `graph.acquaintances` in `family_tree_genogram.py` and add `valid_in_year` / `emotional_filter` to `tree_view_service.py`; verify with tests for the 1995 scenario and open-ended periods.
- [x] 2.4 Replace `apply_friends` by `apply_acquaintances` (union of code and explicit links, one edge per pair, same modes); verify existing friend mode tests still pass plus a test where an explicit acquaintance outside the family is shown near its anchor.
- [x] 2.5 Write `place_floating` in `family_tree_layout.py` (ring search around the first visible anchor, occupied rectangles incl. labels / badges / pet strips, margin, ring limit and fallback) and use it for friends instead of `place_satellites`; update the friend placement tests to the new rule; verify that family positions are identical with friends off and on, and that three friends of an anchor between its spouse and siblings overlap nothing.

## 3. View options

- [x] 3.1 Add `emotional_mode`, `emotional_filter`, `at_year` to `TreeViewState` (JSON, defaults, `render_options_for`) and to `TreeRenderOptions`; verify JSON round trip and old-view defaults in `tests/test_tree_view_service.py`.
- [x] 3.2 Tree Studio Compose menu: emotional lines off / all / filter (group checklist dialog) and a year field; verify in `tests/test_tree_studio_window.py` that the options save with the view.
- [x] 3.3 Face-Local tree tab: the same controls stored in `QSettings`; verify in `tests/test_family_tree_panel.py` that they survive a panel re-creation.

## 4. Drawing

- [x] 4.1 Extend `LineSpec` and the painter with parallel lines, zig-zags, arrow heads and the new middle marks; add the 40-entry `EMOTIONAL_LINES` catalog and colours; verify with tests that every catalog code has a spec, a group and EN + HU strings, and that a controlling line ends in an arrow item at person B.
- [x] 4.2 Draw emotional lines in `connectors.py` (overlay, clipped endpoints, curved offsets for several links, skipped when a person is off-chart, excluded from recolouring) in both render styles; verify with view tests for the conflict line in genogram and the close line in boxes style, two links of one pair, and the hidden-person case.
- [x] 4.3 Acquaintance tooltip on friend lines from `graph.acquaintances`; verify with a view test reading the line item's tooltip.

## 5. Editing

- [x] 5.1 Write `dialogs/person_links_dialog.py` (Emotional and Acquaintances tabs, grouped type picker with line previews, context management); EN + HU strings; verify with offscreen dialog tests for add / edit / delete in both tabs.
- [x] 5.2 Open it from both apps' person context menu and from a button in `FamilyTreeEditorDialog`; verify the menu entries exist in panel and studio tests.
- [x] 5.3 Acquaintance creation from the tree: `acquaintance` in Tree Studio's drop menu, "Add acquaintance" in Face-Local's context menu, `AcquaintanceDialog` with the code checkbox (hidden without anchor code) appending the code via `PersonService.update_person`; verify the drop-with-code scenario in a studio test.
- [x] 5.4 Drag to connect: rubber-band gesture in `interaction.py` (press on person, threshold, target highlight, Escape / empty release cancel, `link_requested` signal; empty-space panning unchanged) and the shared `link_menu.py` handler (emotional / acquaintance / parent / child / spouse / sibling, with Tree Studio's relationship writes moved to a shared helper) wired in both apps; verify with view tests for drag-to-spouse, drag-to-emotional-link, cancel and that a plain click still selects and empty-space drag still pans.

## 6. Integration check

- [x] 6.1 Run the full offscreen test suite and `ruff check` on touched packages; open both apps on a copy of a real DB, record a few emotional and acquaintance links, check that both apps draw them identically, that the year filter works and that the PNG/SVG export matches the screen.
- [x] 6.2 Mark step (6) in `docs/genogram-roadmap.md` as the change `add-genogram-emotional-lines`.

## Workflow follow-up

- Archive after `add-genogram-style` is archived (both add requirements to `family-tree-views`).

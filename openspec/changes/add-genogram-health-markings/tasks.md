# Tasks

## 1. Data model

- [x] 1.1 Add `HealthCondition` and `PersonCondition` models with checks, defensive table creation and idempotent seeding of the 22 built-ins (EN/HU names, colours, areas); verify in `tests/test_health_model.py` that seeding twice gives 22 rows and deleting a person cascades.
- [x] 1.2 Register both tables in the change log with kind `person`; verify a change-log test for a person-condition insert.

## 2. Service

- [x] 2.1 Write `services/health_service.py`: catalog CRUD (built-in and in-use protection), `set_person_conditions` (replace list with order), `conditions_for(pids)`; verify unit tests for each spec rule including the in-use refusal.
- [x] 2.2 `family_tree_genogram.attach_health(session, graph)` filling `graph.conditions`; verify it is empty unless called and carries order, colour, area and status.

## 3. View options

- [x] 3.1 Add `show_health` and `health_style` to `TreeViewState` (JSON, defaults) and `TreeRenderOptions`; verify round trip, old-view defaults and that `export_document` never contains condition data.
- [x] 3.2 Tree Studio Compose menu and Face-Local toolbar controls (layer checkbox + style), loading conditions when on; verify in studio and panel tests that the options persist.

## 4. Drawing

- [x] 4.1 Write `widgets/family_tree/health_fill.py` (classic halves / three-quarters, hatching for suspected, remission marks; quadrants with "+n") and insert it in `node_symbol._add_symbol` in the roadmap z-order; verify view tests for the illness+substance, suspected and three-condition scenarios.
- [x] 4.2 Boxes style colour dots in `node_box.py`; verify a view test with two dots.

## 5. Editing

- [x] 5.1 Write `widgets/health_conditions_editor.py` and embed it in `PersonInfoDialog` (collapsed group), saving via `save_person_dialog`; EN+HU strings; verify an offscreen dialog test that adds two conditions and reloads them.
- [x] 5.2 Write `dialogs/health_catalog_dialog.py` (own conditions add / rename / recolour / delete, built-ins read-only except colour); verify an offscreen test of add and the in-use refusal message.

## 6. Legend and export

- [x] 6.1 Record drawn notations in the view (`_drawn_kinds`, specs, pets, health) and write `widgets/family_tree/legend.py` (`collect_legend`, section registry, `add_legend_box`); verify that a chart with married + divorced couples lists exactly those line entries.
- [x] 6.2 Extend `export_scene` with `legend` and `include_health` (redraw-and-restore when they differ from the screen) and add both checkboxes to `tree_studio/export.py` ("Include legend" pre-ticked from the view's `show_legend`, "Include health markings" off); verify export tests: layer on + option off has no health items in the SVG and the screen still shows them; SVG with legend contains the legend text.
- [x] 6.3 On-screen legend: `LegendOverlay` in the view's viewport corner (collapsible, rebuilt on every `set_graph`), `show_legend` in `TreeViewState` / `TreeRenderOptions` / Face-Local settings with a toggle in both apps; verify view tests that the overlay appears, follows a style switch and is absent from an exported image, plus persistence tests in both apps.

## 7. Integration check

- [x] 7.1 Run the full offscreen test suite and `ruff check` on touched packages; on a copy of a real DB, add conditions to a few persons and check screen, PNG and SVG in both drawing styles, with and without the health export option and legend.
- [x] 7.2 Mark step (7) in `docs/genogram-roadmap.md` as the change `add-genogram-health-markings`.

## Workflow follow-up

- Archive after `add-genogram-style` (and `add-genogram-emotional-lines` if it lands first) are archived.

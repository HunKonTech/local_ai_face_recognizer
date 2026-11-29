# Tasks

## 1. Data model and migration

- [x] 1.1 Add `GENDER_IDENTITIES`, `COUPLE_STATUSES`, `PARENT_KINDS`, `PET_SEXES` constants and the new columns to `Person` (`is_deceased`, `gender_identity`) and `Relationship` (`couple_status`, `parent_kind`, `order_a`, `order_b`) in `app/db/models.py`; extend `_migrate_add_columns`; verify with a migration test that an old-schema DB gains the columns and existing rows read as NULL / 0.
- [x] 1.2 Add the `Pet` model (`pets`, PK/FK `object_id`, ON DELETE CASCADE) and `TaggedObject.pet` one-to-one; defensive `CREATE TABLE IF NOT EXISTS`; verify in `tests/test_object_service.py` that deleting the object deletes its pet row.
- [x] 1.3 Register `pets` in `change_watch_service` (`"object"`, `object_id`); verify in `tests/test_change_watch_service.py` that a pet update writes a change entry for that object id.

## 2. Person attributes

- [x] 2.1 Add an effective-deceased helper (flag or non-blank death date) in the family service and save/load `is_deceased` and `gender_identity` through `FamilyService`; verify with tests for date-implies-deceased, flag-only, and gender identity leaving `gender` and relationship naming unchanged.
- [x] 2.2 Person editor (`dialogs/person_info_dialog.py`): deceased checkbox tied to the death date field (ticked + disabled while non-blank, restores stored value when cleared) and a gender identity combo with a "none" entry; EN+HU strings; verify with an offscreen dialog test of the lock/unlock behaviour.

## 3. Relationship types and marriage order

- [x] 3.1 Write `services/marriage_order.py` (pure `resolve_spouse_order`: manual → start date → family code `Hn` → id) using the existing date parsing and `family_code_interpreter`; verify with unit tests for each priority level, mixed dated/undated, and differing orders for the two partners.
- [x] 3.2 Save/load `couple_status`, `parent_kind`, `order_a`, `order_b` in `FamilyService` (order stored on the correct side regardless of the sorted a/b ids); verify with service tests including a round trip and clearing to NULL.
- [x] 3.3 Relationship editor (`dialogs/family_tree_editor_dialog.py`): couple status combo, parent kind combo (per parent), per-partner order fields showing derived vs manual with a "fill in" action; EN+HU strings for all 18 + 7 names; verify with an offscreen dialog test that a derived value can be stored and cleared.

## 4. Graph data

- [x] 4.1 Extend `FamilyTreeNode` (`is_deceased`, `gender_identity`) and `FamilyTreeGraph` (`couple_status`, `parent_kind`, `spouse_order`, `pets`) and fill them in the existing bulk queries of `family_tree_service.py`; pets (with owners via `owner`/`family` links) only when requested; verify in `tests/test_family_tree_service.py` and check `python scripts/bench_app.py --db <copy>` stays within budget.
- [x] 4.2 Make `compute_layout` order a block's spouses by `spouse_order` instead of id; verify in `tests/test_family_tree_layout.py` that a first spouse is placed left of a second one.

## 5. View options in both apps

- [x] 5.1 Add `TreeRenderOptions` to `app/ui/widgets/family_tree/` and accept it in `FamilyTreeView.set_graph` (default = today's rendering); verify existing `tests/test_family_tree_view.py` passes unchanged.
- [x] 5.2 Add `style`, `index_person_id`, `show_gender_identity`, `show_pets` to `TreeViewState` (JSON keys, defaults when missing, `referenced_ids`/`remap` include the index person); verify in `tests/test_tree_view_service.py` the round trip, an old JSON without the keys, and an unmatched index person on import.
- [x] 5.3 Tree Studio: style switch, gender-identity and pets toggles in the view controls, "Set as index person" / "Reset index person" in the tree context menu, stored in the current view; verify in `tests/test_tree_studio_window.py`.
- [x] 5.4 Face-Local tree tab (`panels/family_tree_panel.py`): the same controls stored in `QSettings`, re-set in retranslate; verify in `tests/test_family_tree_panel.py` that the style survives a panel re-creation.

## 6. Rendering

- [x] 6.1 Write `line_styles.py` (catalog of the 18 couple statuses and 7 parent kinds as `LineSpec`s) and the generic segment painter in `connectors.py`; theme-aware colours in `style.py`; apply in both render styles; verify with a view test that a divorced couple produces a line plus two slash items and a foster child a dotted pen.
- [x] 6.2 Write the `node_symbol.py` mixin: gender shapes, identity shapes when enabled, deceased X / corner marks with age, index ring, label block below with wrapping; select it in `set_graph` by style with the style's column width; verify with view tests per shape and for equal row heights.
- [x] 6.3 Boxes style: deceased cross marker and heavy frame for the index person in `node_box.py`; verify with a view test.
- [x] 6.4 Pets: satellite placement beside the first visible owner, dotted diamond, name label, dotted lines to all visible owners, X when deceased; verify with a view test for one and two owners and that generations are unchanged.
- [x] 6.5 Export: confirm `scene_export` PNG/JPG/SVG output in genogram style (symbols and line marks as vector paths in SVG); verify with an export test that parses the SVG for the slash paths.

## 7. Pets in the object editor

- [x] 7.1 `object_service`: `get_pet` / `set_pet` / `clear_pet`, owner lookup, and pet-data handling in `merge_objects` per spec; verify in `tests/test_object_service.py` (mark, unmark, merge into non-pet, merge into pet).
- [x] 7.2 `dialogs/object_info_dialog.py`: "Pet" checkbox with species, sex, birth and death date fields; unmark asks for confirmation; EN+HU strings; verify with an offscreen dialog test.

## 8. Integration check

- [x] 8.1 Run the full test suite offscreen and `ruff check` on the touched packages; open Face-Local and Tree Studio on a copy of a real DB, switch both to genogram style, and check that the same view looks the same in both apps in light and dark theme, and that the PNG and SVG exports match the screen.
- [x] 8.2 Update `docs/genogram-roadmap.md` to mark step (5) as an OpenSpec change (`add-genogram-style`); verify the link text matches the change name.

## Workflow follow-up

- Archive the change with `/opsx:archive` after review.

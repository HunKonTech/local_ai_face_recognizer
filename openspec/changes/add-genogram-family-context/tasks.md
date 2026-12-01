# Tasks

## 1. Data model

- [x] 1.1 Add the seven models (`Pregnancy`, `TwinSet`, `TwinMember`, `CulturalBackground`, `PersonBackground`, `Household`, `HouseholdMember`) with checks and FKs, defensive table creation and change-log registration; verify in `tests/test_family_context_model.py` the cascades, `UNIQUE(person_id)` on twin members and change entries for a pregnancy insert.

## 2. Services

- [x] 2.1 `services/birth_event_service.py` (CRUD, at-least-one-parent rule, orphan cleanup after parent deletion, stillbirth person link); verify unit tests for each spec rule.
- [x] 2.2 `services/twin_service.py` (sets, one set per person, shared-parent warning result, auto-delete under two members, same-birth-date suggestion); verify unit tests including triplets.
- [x] 2.3 `services/background_service.py` and `services/household_service.py` (catalog with in-use protection, ordered person backgrounds, households with member periods, `valid_in_year`); verify unit tests including the 1975 membership scenario.
- [x] 2.4 Load layer data in `family_tree_genogram.py` (`attach_birth_events`, `attach_twins`, `attach_backgrounds`, `attach_households`), each only when its layer or export option is on; verify graph tests.

## 3. Layout

- [x] 3.1 Synthetic event nodes ordered by date among their siblings, each in a normal sibling column (decision recorded in design.md: no per-node width — the layout's uniform step would need a rewrite) and drawn small; verify `tests/test_family_tree_layout.py`: unchanged results without events, the 1955 / 1958 / 1962 ordering scenario, no row height change.
- [x] 3.2 Twin adjacency via the sibling key; verify a layout test that twins with other siblings between them by id are placed next to each other.

## 4. View options

- [x] 4.1 Add the four flags to `TreeViewState` (JSON, defaults), `TreeRenderOptions` and Face-Local settings, with controls in Tree Studio's Compose menu and the Face-Local toolbar; verify round trip, old-view defaults and persistence tests in both apps.

## 5. Drawing

- [x] 5.1 Birth event marks (triangle, miscarriage dot, abortion X, half-size stillbirth symbol with X) and their drops from the couple line; verify view tests per outcome and the linked-person stillbirth.
- [x] 5.2 Twin drawing (shared apex, identical bar, unknown "?"); verify a view test for identical twins.
- [x] 5.3 Background pattern layer (9 textures, vertical stripes, below health fills) and boxes-style swatches; verify view tests for one and two backgrounds and the z-order relative to health fills.
- [x] 5.4 `household_frames.py` (rounded frame or dashed fallback, year filter); verify view tests for the adjacent and scattered scenarios.

## 6. Editing

- [x] 6.1 `dialogs/birth_event_dialog.py` with entries from the couple details dialog and the relationship editor; EN+HU; verify an offscreen test adding an abortion for a couple.
- [x] 6.2 Twins in the relationship editor (picker, kind, shared-parent warning, same-birth-date suggestion banner); verify an offscreen test of the suggestion that stores nothing until accepted.
- [x] 6.3 Backgrounds section in the person editor and the background catalog dialog (pattern previews); verify an offscreen test assigning two backgrounds in order.
- [x] 6.4 `dialogs/households_dialog.py` from both apps' person context menu; verify an offscreen test creating a household with three members.

## 7. Legend and export

- [x] 7.1 Register legend sections for birth events, twins, backgrounds (user names) and households; verify a legend test with a named background.
- [x] 7.2 `export_scene(include_birth_events=False)` with redraw-and-restore and the export dialog checkbox; confirm `export_document` holds none of the new data; verify export tests for the shown-on-screen-but-not-exported scenario and a JSON check.

## 8. Integration check

- [x] 8.1 Run the full offscreen test suite and `ruff check` on touched packages; on a copy of a real DB record a pregnancy outcome, twins, two backgrounds and a household, and compare screen, PNG and SVG in both apps with layers on and off.
- [x] 8.2 Mark step (8) in `docs/genogram-roadmap.md` as the change `add-genogram-family-context`.

## Workflow follow-up

- Apply and archive after `add-genogram-style`, `add-genogram-emotional-lines` and `add-genogram-health-markings`.

# Design: add-genogram-health-markings

## Context

See `proposal.md` and `specs/`. Relevant state after `add-genogram-style`:

- Genogram symbols are drawn by `widgets/family_tree/node_symbol.py`
  (`symbol_path(kind, size)`, white fill, then identity marks, deceased marks,
  labels). Boxes by `node_box.py`.
- Options reach the view as `TreeRenderOptions`; Tree Studio from
  `TreeViewState`, Face-Local from `QSettings`.
- Image export exists only in Tree Studio (`tree_studio/export.py` dialog →
  `scene_export.export_scene(view, path, show_markers=…)`), which renders the
  live scene after temporarily clearing selection.
- The view JSON (`TreeViewService.export_document`) contains only view state
  and person identity data — no per-person data — so health data is already
  excluded; the spec makes that a guarantee.
- Roadmap layer order inside a symbol: background pattern (8) → health fill →
  outline + identity mark → deceased mark → index ring.

## Goals / Non-Goals

**Goals:** health fills that never appear unless both the view layer (screen)
or the export option (file) asks for them; a legend that (8) can extend by
registering entries; one fill painter for both styles.

**Non-Goals:** medical detail beyond category/status/onset; ICD codes;
per-condition privacy levels; health data in search or person lists.

## Decisions

### D1. Tables

`health_conditions(code PK, name_en, name_hu, color, area CHECK in
('illness','substance'), sort_order, is_builtin)` seeded idempotently with the
22 built-ins (codes as in the spec, colours from the legend PDF palette);
user conditions get `u_<n>` codes. `person_conditions(person_id FK CASCADE,
condition_code FK, status CHECK in ('active','suspected','remission'),
onset_date, note, sort_order, PRIMARY KEY(person_id, condition_code))`.
`sort_order` gives the "order assigned" used by quadrants and classic colour
choice. Both tables registered in the change log with kind `person`.

*Alternative:* dynamic person fields with a "genogram role" (earlier roadmap
idea) — rejected by the user in favour of a fixed, extensible list; fields
cannot express colour, area and status.

### D2. Load only when needed

`family_tree_genogram.attach_health(session, graph)` fills
`graph.conditions: dict[pid, tuple[ConditionMark(code, color, area, status)]]`.
Callers invoke it only when the view's health layer is on or an export with
health markings is running, so health data is not read into memory for
ordinary use.

### D3. Fill painter

`widgets/family_tree/health_fill.py`:
`health_items(kind, size, marks, style) -> list[QGraphicsItem]` builds clip
paths from `symbol_path(kind, size)` intersected with half / quarter
rectangles, filled solid or with a `Qt.BDiagPattern` brush for suspected;
remission adds the vertical / horizontal stroke. `node_symbol._add_symbol`
inserts these between the white fill and the outline (z-order per roadmap).
Boxes style: up to 6 dots (8 px) in the box's bottom-right corner, "+n" when
more.

### D4. Export without health markings

`export_scene(..., include_health: bool = False, legend: bool = False)`.
When the view currently shows health markings and `include_health` is
False, the export redraws the scene with a copy of the options with the
health layer off, renders, and restores — the same save / restore pattern
already used for selection and markers. When `include_health` is True and
the layer is off on screen, it loads conditions and redraws with the layer on.

### D5. Legend

`widgets/family_tree/legend.py`:

- `collect_legend(view) -> list[LegendEntry(section, key, label, painter)]`
  walks what was drawn: node kinds and markers (recorded by the symbol /
  box mixins in `view._drawn_kinds`), couple / parent / emotional spec codes
  (`connector_items[*]["spec"]` plus emotional items), pets, health codes.
- A registry `LEGEND_SECTIONS` lets later steps ((8)) add sections without
  touching this module's core.
- `add_legend_box(scene, entries, top_y, lang)` lays entries out in columns
  under the chart (sample 40×16 + label), framed; scene rect grows to include
  it; removed after export.
- **On screen**: `LegendOverlay(QWidget)` is a child of the view's viewport,
  anchored to the bottom-right corner (repositioned in `resizeEvent`), so it
  does not scroll or zoom with the scene. It renders the same entries (one
  column, scrollable when tall), has a title bar with a collapse arrow, and is
  rebuilt at the end of every `set_graph`. Because it is a widget, not a
  scene item, `export_scene` never captures it; the export adds its own box
  when "Include legend" is on.
- `TreeViewState.show_legend: bool = False` (JSON `showLegend`), same field in
  `TreeRenderOptions`, Face-Local key `family_tree/show_legend`; controls next
  to the health toggle in both apps. The Tree Studio export dialog pre-ticks
  "Include legend" from it.

### D6. View state

`TreeViewState.show_health: bool = False`, `health_style: "classic" |
"quadrants" = "classic"` (JSON `showHealth`, `healthStyle`); same fields in
`TreeRenderOptions`; Face-Local keys `family_tree/show_health`,
`family_tree/health_style`. Controls: Tree Studio Compose menu, Face-Local
toolbar (checkbox + style combo).

### D7. Editing

`widgets/health_conditions_editor.py` (embedded in `PersonInfoDialog` as a
collapsible "Health" group, collapsed by default): rows of condition combo
(grouped by area, colour swatch) + status combo + onset + note; saved in
`save_person_dialog` through `HealthService.set_person_conditions` in the
same transaction as the other person fields. A "Manage conditions…" button
opens `dialogs/health_catalog_dialog.py` (add / rename / recolour / delete
own conditions; built-ins read-only except colour).

## Risks / Trade-offs

- [Sensitive data shown by accident on a shared screen] → layer off by
  default; the toggle is per view, not global; export has its own default-off
  switch.
- [22 colours hard to tell apart in small quadrants] → colours from the
  legend palette; the legend names them; quadrants only in genogram style.
- [Legend becomes long on big charts] → only used entries; columns sized to
  chart width.
- [Redraw for export doubles export time] → only when screen and export
  settings differ.

## Migration Plan

New tables via `create_all` plus defensive `CREATE TABLE IF NOT EXISTS`;
idempotent seeding. No existing data touched. Rollback: older versions ignore
the tables.

## Decisions taken during implementation

- Tables are in `app/db/genogram_models.py` with the other genogram tables;
  built-ins are seeded by the shared `seed_genogram_catalogs`. Built-in
  colours approximate the legend PDF palette (hex values in
  `BUILTIN_HEALTH_CONDITIONS`).
- `health_conditions` (text primary key) is registered in the change log by
  SQLite `rowid`; `person_conditions` by `person_id`.
- Own conditions have one name for both languages and codes `u_<n>`.
  Built-ins: only the colour can be changed.
- Classic style details: with both an illness and a substance condition the
  illness fills the left half and the substance the bottom-right quarter
  (three quarters together). Remission draws the bottom-left quarter plus a
  vertical stroke (illness) or a horizontal stroke (substance).
- The symbol is now drawn as three layers (white fill, health fill, outline
  on top), so the selection pen stays visible over fills. A
  `_layer_items_under_health` hook is reserved for the background patterns
  of step (8).
- The person editor's Health group is a checkable `QGroupBox`, unchecked
  (collapsed) by default; it shows the count of conditions in its title and
  only writes when its content changed.
- The legend reads the conditions' names from the catalog at build time
  (one query); everything else comes from what the view drew.
- Export: when the screen and the export setting for health differ, the
  chart is redrawn for the export and restored, keeping the scroll position.

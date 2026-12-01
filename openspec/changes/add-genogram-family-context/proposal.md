# Proposal: add-genogram-family-context

## Why

The genogram notation also covers pregnancies and their outcomes
(miscarriage, abortion, stillbirth), twins, cultural / ethnic background and
households (who lived together). None of these can be recorded or drawn yet,
so a family history that includes them cannot be told on the chart. They are
sensitive or easily misread, so they must be off by default and kept out of
shared files unless chosen. This is step (8) of `docs/genogram-roadmap.md`,
completing the notation after `add-genogram-style`, (6)
`add-genogram-emotional-lines` (year filter) and (7)
`add-genogram-health-markings` (legend, symbol layers).

## What Changes

- **Birth events**: a separate record (not a person) for a pregnancy and its
  outcome — ongoing pregnancy, miscarriage, abortion, stillbirth — with
  optional mother and father, date, sex, gestation weeks and note. A
  stillbirth can point to an existing person (e.g. one with a gravestone
  photo), who is then drawn half-size with an X. Drawn as small notation
  symbols among the siblings in date order. Hidden by default in the view;
  a separate export option, off by default, controls images and JSON.
- **Twins**: twin sets (fraternal, identical, unknown) of two or more
  siblings; drawn side by side with their child lines starting from one
  point, identical twins with a short connecting bar. Siblings with the same
  exact birth date are offered as a twin set (never created automatically).
- **Cultural background**: a user-defined list of backgrounds, each with a
  name, one of 9 fill patterns and a colour; persons can have several. In
  genogram style the symbol is filled with the pattern (vertical stripes per
  background). Off by default per view; legend lists the user's names.
- **Households**: who lived together, with optional place and period, and
  per-member periods. Drawn as a rounded frame around the members, or a thin
  dashed connector when a frame would enclose other people. Off by default;
  follows the view's year filter.
- Legend entries for all of the above.

## Capabilities

### New Capabilities
- `genogram-birth-events`: pregnancy records, outcomes, drawing and their
  privacy defaults.
- `genogram-twins`: twin sets, suggestion and drawing.
- `genogram-cultural-background`: background catalog, person backgrounds and
  pattern fills.
- `genogram-households`: households, memberships over time and their frames.

### Modified Capabilities
- `family-tree-views`: views save the four new layer switches.
- `family-tree-image-export`: separate export option for birth events.
- `genogram-legend`: legend sections for the new notations.
- `external-change-notification`: the new tables are recorded.

## Impact

- **DB**: `pregnancies`, `twin_sets`, `twin_members`, `cultural_backgrounds`,
  `person_backgrounds`, `households`, `household_members`; change-log
  registration.
- **Services**: `birth_event_service.py`, `twin_service.py`,
  `background_service.py`, `household_service.py`; `family_tree_genogram.py`
  (graph data per layer); `family_tree_layout.py` (event nodes, twin blocks).
- **UI**: `node_symbol.py` (half-size stillbirth, pattern layer),
  `connectors.py` (event drops, twin junctions), new `widgets/family_tree/
  household_frames.py`, editors (pregnancy dialog, twins in the relationship
  editor, backgrounds in the person editor, household dialog), view controls
  in both apps, export option, legend sections, i18n EN + HU.
- **Depends on** `add-genogram-style`, `add-genogram-emotional-lines`
  (`at_year`) and `add-genogram-health-markings` (legend registry, symbol
  layer order).

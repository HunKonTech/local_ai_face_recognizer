# Proposal: add-genogram-health-markings

## Why

A medical genogram shows illnesses and substance use on the person symbols
(half or quarter fills in category colours), and every shared genogram needs a
legend so readers know what lines and colours mean. Face-Local can store
neither: health data has no place in the model, and exports have no legend.
Health data is sensitive, so it must stay hidden unless the user deliberately
shows or exports it. This is step (7) of `docs/genogram-roadmap.md`, building
on `add-genogram-style` and, for the legend's line entries, on
`add-genogram-emotional-lines` when present.

## What Changes

- **Condition catalog**: a fixed, extensible list of health conditions. 22
  built-in categories from the genogram legend (cardiac, cancer, diabetes,
  mental health, substance use, alcohol, neurological, respiratory,
  autoimmune, genetic, reproductive, anxiety, bipolar, depression, PTSD,
  other, OCD, ADHD, eating disorder, schizophrenia, trauma, learning
  disorder), each with a colour and an area (illness = left half, substance
  = bottom half). Users can add own conditions, choosing the colour and area.
- **Person conditions**: a person can have several conditions, each with a
  status (active, suspected, in remission / recovering), an optional onset
  date and an optional note; edited in a "Health" section of the person
  editor.
- **Drawing**: in genogram style, fills on the symbol — *classic* (illness
  left half, substance bottom half, both three quarters; suspected hatched;
  remission / recovery as the bottom-left quarter with a vertical / horizontal
  line) or *quadrants* (one corner per condition, up to four). In boxes style
  a row of small colour dots. Health layer **off by default**, per view.
- **Legend**: generated from what the chart actually uses (person shapes,
  markers, couple / parent / emotional line types, health categories).
  Switchable **on screen** (a collapsible box in the tree view's corner, per
  view, both apps) and **in the export** (a box below the chart; the export
  option starts from the screen setting and can be changed).
- **Privacy**: image export has a separate "include health markings" option,
  **off by default** and independent of the view; the view JSON never
  contains health data.

## Capabilities

### New Capabilities
- `genogram-health-markings`: condition catalog, person conditions, their
  editing and drawing styles, and the privacy defaults.
- `genogram-legend`: building the legend from the notations used on a chart
  and placing it in exports.

### Modified Capabilities
- `family-tree-image-export`: export options for the legend and for health
  markings.
- `family-tree-views`: views save the health layer and drawing style.
- `external-change-notification`: writes to the condition tables are
  recorded.

## Impact

- **DB**: `health_conditions` (seeded with 22 built-ins), `person_conditions`;
  change-log registration.
- **Services**: new `health_service.py`; `family_tree_genogram.py` loads
  conditions only when the layer is on.
- **UI**: `widgets/family_tree/health_fill.py` (fills), new
  `widgets/family_tree/legend.py`, `scene_export.py` (legend box, health
  toggle), `tree_studio/export.py` (two checkboxes), person editor health
  section (`widgets/health_conditions_editor.py`), condition catalog dialog,
  view controls in both apps, i18n EN + HU.
- **Depends on** `add-genogram-style`. Uses (6)'s emotional catalog in the
  legend if it is installed; works without it. Out of scope: birth events,
  twins, background, households (8) — (8) extends the legend.

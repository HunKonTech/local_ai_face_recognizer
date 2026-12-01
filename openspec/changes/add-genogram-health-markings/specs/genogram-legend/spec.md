# Spec Delta

## Purpose

Builds a legend from the genogram notations a chart actually uses, so every exported genogram can explain its shapes, lines and colours to the reader.

## ADDED Requirements

### Requirement: Legend content from the chart
The legend SHALL list exactly the notations drawn on the chart being exported: person shapes, deceased and index markers, couple line types, parent–child line types, emotional line types (when present), pets and health conditions, each with its drawn sample and localized name. Notations not on the chart SHALL NOT be listed.

#### Scenario: Only used items
- **WHEN** the chart has married and divorced couples and no adopted child
- **THEN** the legend shows married and divorced lines and no adopted line

#### Scenario: Health entries
- **WHEN** health markings are included and A has cardiac
- **THEN** the legend has a cardiac entry with its colour

### Requirement: Legend on screen
Each view SHALL have a "Show legend" setting, off by default, available in the Face-Local tree tab and in Tree Studio. When on, the legend SHALL be shown as a box in a corner of the tree view that stays in place while the chart is scrolled or zoomed, can be collapsed to its title, and SHALL update when the chart is redrawn.

#### Scenario: Toggle on screen
- **WHEN** the user turns on "Show legend" in the tree tab
- **THEN** a legend box appears in the view's corner listing the notations on the chart

#### Scenario: Follows the chart
- **WHEN** the legend is shown and the user switches the style from boxes to genogram
- **THEN** the legend lists the genogram shapes used

#### Scenario: Default
- **WHEN** a new view is opened
- **THEN** no legend is shown

### Requirement: Legend in export
The export dialog's "Include legend" option SHALL be pre-set from the view's "Show legend" setting and can be changed independently. When enabled, the legend SHALL be drawn as a framed box below the chart in PNG, JPG and SVG exports, in the current language; the on-screen corner box SHALL NOT appear in the export.

#### Scenario: SVG with legend
- **WHEN** the user exports to SVG with the legend enabled
- **THEN** the file contains the legend box as vector shapes and text below the chart

#### Scenario: Shown on screen, not exported
- **WHEN** the legend is shown on screen and the user unticks "Include legend" in the export dialog
- **THEN** the exported image has no legend and the screen still shows it

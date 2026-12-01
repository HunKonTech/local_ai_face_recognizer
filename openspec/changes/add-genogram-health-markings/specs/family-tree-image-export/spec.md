# Spec Delta

## ADDED Requirements

### Requirement: Legend option in export
The export dialog SHALL offer "Include legend", pre-set from the view's "Show legend" setting. When on, the exported image SHALL contain the legend box.

#### Scenario: Legend hidden in the view
- **WHEN** the view does not show the legend and the user exports without changing options
- **THEN** the image has no legend

#### Scenario: Legend shown in the view
- **WHEN** the view shows the legend and the user exports without changing options
- **THEN** the image contains the legend box

### Requirement: Health markings option in export
The export dialog SHALL offer "Include health markings", off by default and independent of the view's health layer. When off, the exported image SHALL show no health fills, dots or legend entries, even if they are shown on screen.

#### Scenario: Layer on, export option off
- **WHEN** the health layer is on in the view and the user exports with the option off
- **THEN** the image contains no health markings and the screen still shows them afterwards

#### Scenario: Both on
- **WHEN** the health layer is on and the export option is on
- **THEN** the image shows the health markings as on screen

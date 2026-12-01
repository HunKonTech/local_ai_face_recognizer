# Spec Delta

## ADDED Requirements

### Requirement: Health options in views
A saved view and its JSON export SHALL include the health layer setting, the drawing style and the "Show legend" setting. The Face-Local tree tab SHALL offer the same options and remember them between runs. Views saved before this change SHALL load with the layer off, the classic style and no legend.

#### Scenario: Round trip
- **WHEN** a view with the health layer on in quadrant style is saved and loaded
- **THEN** it shows health markings in quadrant style

#### Scenario: Old view
- **WHEN** a view saved before this change is loaded
- **THEN** the health layer is off

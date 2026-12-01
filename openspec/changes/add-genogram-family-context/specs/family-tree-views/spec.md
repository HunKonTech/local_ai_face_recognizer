# Spec Delta

## ADDED Requirements

### Requirement: Family context options in views
A saved view and its JSON export SHALL include the birth-events, backgrounds, households and twins settings; birth events, backgrounds and households SHALL default to off and twins to on. The Face-Local tree tab SHALL offer the same switches and remember them between runs. Older views SHALL load with these defaults.

#### Scenario: Round trip
- **WHEN** a view with households and backgrounds on is saved and loaded
- **THEN** households and backgrounds are shown

#### Scenario: Old view
- **WHEN** a view saved before this change is loaded
- **THEN** birth events, backgrounds and households are off

# Spec Delta

## Purpose

Lets the user define cultural or ethnic backgrounds as named fill patterns and show them on genogram symbols, with meanings explained by the legend.

## ADDED Requirements

### Requirement: Background catalog
The user SHALL be able to define backgrounds, each with a name, one of nine patterns (horizontal, vertical, diagonal right, diagonal left, grid, dots, waves, braid, checkerboard) and a colour, and rename, change or delete them. The catalog SHALL start empty. A background assigned to a person SHALL NOT be deletable.

#### Scenario: Define
- **WHEN** the user adds "Székely" with pattern waves in green
- **THEN** it can be assigned to persons

### Requirement: Person backgrounds
A person SHALL be able to have several backgrounds in a chosen order, edited in the person editor.

#### Scenario: Mixed background
- **WHEN** the user assigns two backgrounds to A
- **THEN** both are stored in the chosen order

### Requirement: Background drawing
When backgrounds are shown, in genogram style a person's symbol SHALL be filled with the pattern and colour of their background, split into equal vertical stripes for several backgrounds, beneath health fills and markers. In boxes style a small pattern swatch per background SHALL be shown. The setting SHALL be off by default.

#### Scenario: Two backgrounds
- **WHEN** A has two backgrounds and backgrounds are shown in genogram style
- **THEN** A's symbol shows the two patterns in a left and a right stripe

#### Scenario: Default
- **WHEN** a new view is opened
- **THEN** no background pattern is drawn

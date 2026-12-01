# Spec Delta

## Purpose

Records who lived together, where and when, and marks those households on the family tree.

## ADDED Requirements

### Requirement: Households
The user SHALL be able to record a household with an optional name, optional place (an existing place), optional start and end date and note, and add persons as members, each with an optional own start and end date. Deleting a person SHALL remove their memberships.

#### Scenario: Child moves out
- **WHEN** household H has parents P, M from 1950 and child C from 1952 to 1970
- **THEN** the memberships are stored with those periods

### Requirement: Household frames
When households are shown, the visible members of each household SHALL be enclosed in a rounded frame in the household's colour. When such a frame would also enclose persons who are not members, the members SHALL instead be joined by a thin dashed line in that colour. Frames SHALL NOT change the layout. The setting SHALL be off by default.

#### Scenario: Adjacent members
- **WHEN** P, M and their child C form a household and are drawn in a compact block
- **THEN** one rounded frame encloses P, M and C

#### Scenario: Scattered members
- **WHEN** a household's members are far apart with other persons between them
- **THEN** they are joined by a thin dashed line instead of a frame

### Requirement: Households and the year filter
When the view has a year filter, only households and memberships valid in that year SHALL be drawn.

#### Scenario: 1975
- **WHEN** the view year is 1975 and C's membership ended in 1970
- **THEN** the frame of H encloses P and M only

### Requirement: Editing households
A person's context menu SHALL offer "Households…" listing the person's households, to create, edit and delete them and manage members.

#### Scenario: Create from person
- **WHEN** the user opens Households on P, creates a household and adds M and C
- **THEN** the household with P, M and C is stored

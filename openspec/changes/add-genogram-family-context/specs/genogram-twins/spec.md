# Spec Delta

## Purpose

Records which siblings are twins (fraternal, identical or unknown) and draws them in the genogram's twin notation.

## ADDED Requirements

### Requirement: Twin sets
The user SHALL be able to group two or more persons into a twin set with a kind (fraternal, identical, unknown). A person SHALL belong to at most one twin set. When the members share no parent, the editor SHALL warn but still allow saving. Deleting a member SHALL remove them from the set; a set with fewer than two members SHALL be deleted.

#### Scenario: Triplets
- **WHEN** the user groups A, B and C as identical
- **THEN** one identical twin set with three members is stored

#### Scenario: No shared parent
- **WHEN** the user groups A and D who have no common parent
- **THEN** a warning is shown and the set can still be saved

### Requirement: Twin suggestion
When the user opens the relationship editor of a person who has a sibling with exactly the same complete birth date and neither is in a twin set, the editor SHALL offer to create a twin set; it SHALL NOT create one automatically.

#### Scenario: Same birth date
- **WHEN** siblings A and B were both born 1950.03.12 and are not twins yet
- **THEN** A's relationship editor offers "Mark as twins" and nothing is stored until the user accepts

### Requirement: Twin drawing
Members of a twin set that are visible SHALL be placed next to each other among their siblings, and their child lines SHALL start from one point on the sibling line. Identical twins SHALL have a short horizontal bar between their lines; unknown kind SHALL show a small "?" at the point.

#### Scenario: Identical twins
- **WHEN** A and B are identical twins and both visible
- **THEN** they are adjacent, their lines meet in one point and a bar joins the two lines

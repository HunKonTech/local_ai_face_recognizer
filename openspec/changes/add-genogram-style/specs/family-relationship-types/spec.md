# Spec Delta

## Purpose

Records what kind of bond a stored couple or parent–child relationship is, and in which order a person's marriages follow each other, so the tree can draw and order them correctly.

## ADDED Requirements

### Requirement: Couple status
A spouse relationship SHALL have an optional couple status from a fixed list: dating, cohabiting, engaged, married, partnership, unknown, separated_physical, separated_legal, divorced, remarried, annulled, widowed, affair, affair_separated, affair_ended, affair_married, one_night, rape. A relationship without a status SHALL be treated as married. Existing relationships SHALL keep no status after upgrade.

#### Scenario: Existing data after upgrade
- **WHEN** the app opens a database created before this change
- **THEN** every spouse relationship has no status and is shown as married

#### Scenario: Set status
- **WHEN** the user sets a couple's status to engaged in the relationship editor and saves
- **THEN** the relationship is stored with status engaged and drawn as engaged

### Requirement: Parent-child kind
A parent–child relationship SHALL have an optional kind from a fixed list: biological, adopted, foster, step, surrogate, sperm_donor, egg_donor. A relationship without a kind SHALL be treated as biological. The kind SHALL be set per parent, so one child can have a biological and a step parent.

#### Scenario: Step parent
- **WHEN** child C has mother M (no kind) and stepfather S (kind step)
- **THEN** C is M's biological child and S's step child

### Requirement: Status and kind editing
The relationship editor SHALL let the user choose the couple status for a spouse relationship and the kind for a parent–child relationship, with localized names (EN and HU), and SHALL allow clearing the choice back to the default.

#### Scenario: Clear status
- **WHEN** the user clears a divorced couple's status and saves
- **THEN** the relationship has no status and is drawn as married

### Requirement: Marriage order per person
Each partner of a spouse relationship SHALL have an optional manual marriage order (1, 2, 3, ...) for that partner, stored separately for the two partners, because the same relationship can be one partner's first and the other's second.

#### Scenario: Different order for partners
- **WHEN** Anna's order is set to 2 and Béla's to 1 on their spouse relationship
- **THEN** the relationship is Anna's second and Béla's first

### Requirement: Derived marriage order
When a partner has no manual order, the person's effective marriage order SHALL be derived, in this priority: the manual order; then the order of the person's relationships by start date (relationships without a date after dated ones); then the spouse index `n` from a family code suffix `Hn` that links the spouse to the person; then a stable fallback order.

#### Scenario: From start dates
- **WHEN** person P has spouse relationships starting 1960 and 1948 and no manual order
- **THEN** the 1948 relationship is P's first and the 1960 one P's second

#### Scenario: From family code
- **WHEN** P has code `G1`, spouses S1 with code `G1H2` and S2 with code `G1H1`, and no dates or manual order
- **THEN** S2 is P's first spouse and S1 P's second

#### Scenario: Manual wins
- **WHEN** the dates say first but the manual order says 2
- **THEN** the effective order is 2

### Requirement: Marriage order editing
The relationship editor SHALL show each partner's effective marriage order, mark whether it is manual or derived, and offer to store a derived value as manual. Clearing a manual value SHALL return to the derived order.

#### Scenario: Accept derived value
- **WHEN** the editor shows a derived order 2 for Anna and the user chooses to fill it in
- **THEN** Anna's manual order is stored as 2

### Requirement: Drawing order of a person's partners
The tree SHALL place a person's partners by effective marriage order, earlier relationships further left than later ones where the layout allows.

#### Scenario: Two marriages
- **WHEN** person P has a first spouse S1 and a second spouse S2
- **THEN** S1 is drawn to the left of S2

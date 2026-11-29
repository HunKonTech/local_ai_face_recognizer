# Spec Delta

## Purpose

Stores whether a person is deceased even when no death date is known, and an optional gender identity alongside the binary gender, so genogram symbols can be drawn from them.

## ADDED Requirements

### Requirement: Deceased flag
A person SHALL have a deceased flag. A person SHALL count as deceased when the flag is set or a death date is filled in. Existing persons SHALL have the flag unset after upgrade; those with a death date SHALL still count as deceased.

#### Scenario: Death date implies deceased
- **WHEN** person A has death date "1994" and the flag unset
- **THEN** A counts as deceased

#### Scenario: Unknown date
- **WHEN** the user sets the deceased flag for person B without a death date
- **THEN** B counts as deceased

### Requirement: Deceased flag editing
The person editor SHALL show the deceased flag. While a death date is filled in, the flag SHALL be shown ticked and SHALL NOT be editable. When the death date is cleared, the flag SHALL become editable again and keep its stored value.

#### Scenario: Typing a date
- **WHEN** the user types a death date into an empty death date field
- **THEN** the deceased flag becomes ticked and locked

#### Scenario: Clearing the date
- **WHEN** the user clears the death date of a person whose stored flag is unset
- **THEN** the flag becomes editable and unticked

### Requirement: Binary gender stays the default
The existing male / female gender SHALL remain the person's gender for relationship naming, labels and the default symbol. Adding a gender identity SHALL NOT change it.

#### Scenario: Relationship naming unchanged
- **WHEN** person A is male with gender identity `trans_female`
- **THEN** relationship descriptions that depend on gender still treat A as male

### Requirement: Gender identity
A person SHALL have an optional gender identity from a fixed list: trans_male, trans_female, nonbinary, intersex, other. No value SHALL mean the identity follows the binary gender. The person editor SHALL let the user choose or clear it, with localized names (EN and HU).

#### Scenario: Set identity
- **WHEN** the user sets person A's gender identity to nonbinary and saves
- **THEN** A's gender identity is stored as nonbinary and A's gender is unchanged

#### Scenario: Clear identity
- **WHEN** the user clears A's gender identity
- **THEN** A has no gender identity

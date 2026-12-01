# Spec Delta

## Purpose

Records where two people know each other from (friend, colleague, classmate, ...), as explicit links next to the friend links derived from family codes, so the tree can show a person's wider circle without mixing it up with the emotional quality of the relationship.

## ADDED Requirements

### Requirement: Acquaintance contexts
The system SHALL keep a list of acquaintance contexts with English and Hungarian names, containing the built-in contexts friend, colleague, classmate, comrade-in-arms, neighbour and other. The user SHALL be able to add, rename and delete own contexts. Built-in contexts and contexts in use SHALL NOT be deletable.

#### Scenario: Add a context
- **WHEN** the user adds the context "Teammate"
- **THEN** it can be chosen for acquaintance links

#### Scenario: Context in use
- **WHEN** the user deletes a context used by an acquaintance link
- **THEN** the deletion is refused with a message

### Requirement: Explicit acquaintance links
The user SHALL be able to record that two different persons know each other, with an optional context, optional start and end dates and an optional note. A pair SHALL be able to have several acquaintance links with different contexts. The link SHALL be symmetric. Deleting a person SHALL delete their acquaintance links.

#### Scenario: Two contexts
- **WHEN** the user records A–B as classmates (1980–1984) and as colleagues (from 1995)
- **THEN** both links are stored for the pair

#### Scenario: Same context twice
- **WHEN** the user records A–B as colleagues a second time without a period
- **THEN** no duplicate link is stored

### Requirement: Merge with family-code friends
A friend link derived from a family code SHALL count as an acquaintance with unspecified context. When the same pair also has explicit acquaintance links, the pair SHALL be drawn with one line only.

#### Scenario: Code and explicit link
- **WHEN** F has code `C81B`, A has `C81`, and A–F is also recorded as colleagues
- **THEN** one dashed line connects A and F

### Requirement: Acquaintance details on hover
Hovering an acquaintance line SHALL show the pair's contexts and periods, or "unspecified" for code-derived links.

#### Scenario: Tooltip
- **WHEN** the user hovers the A–B line of classmates (1980–1984)
- **THEN** a tooltip shows the classmate context with 1980–1984

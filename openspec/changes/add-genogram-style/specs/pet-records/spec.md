# Spec Delta

## Purpose

Lets a tagged object be marked as a pet with its own life data, so pets can be shown on the family tree next to their owners while remaining ordinary tagged objects everywhere else.

## ADDED Requirements

### Requirement: Mark an object as a pet
A tagged object SHALL be markable as a pet. Pet data SHALL be stored separately from the object, keyed by the object, with optional species, sex (male, female, unknown), birth date and death date (flexible date strings like person dates). The object's own data SHALL NOT change when it is marked or unmarked as a pet.

#### Scenario: Mark as pet
- **WHEN** the user ticks "Pet" on object "Dsin" and enters species "dog" and birth date "2012"
- **THEN** "Dsin" is a pet with species dog and birth date 2012, and its name, description and occurrences are unchanged

#### Scenario: Unmark
- **WHEN** the user unticks "Pet" on a pet object and confirms
- **THEN** the pet data is removed and the object remains with its occurrences and person links

### Requirement: Pet data follows the object
When a pet object is deleted, its pet data SHALL be deleted. When pet objects are merged, the surviving object SHALL keep its own pet data, or take over the merged object's pet data when it has none.

#### Scenario: Delete object
- **WHEN** pet object "Dsin" is deleted
- **THEN** no pet data for it remains

#### Scenario: Merge into non-pet
- **WHEN** pet object A is merged into object B that is not a pet
- **THEN** B becomes a pet with A's pet data

### Requirement: Pet owners
A pet's owners SHALL be the persons linked to the object with role owner or family. No separate owner list SHALL be kept.

#### Scenario: Owner from link
- **WHEN** Pósa Jenő is linked to pet "Dsin" with role owner
- **THEN** Pósa Jenő is an owner of "Dsin"

#### Scenario: Other roles
- **WHEN** a person is linked to a pet only with role creator
- **THEN** that person is not an owner of the pet

### Requirement: Deceased pet
A pet SHALL count as deceased when its death date is filled in.

#### Scenario: Death date
- **WHEN** pet "Dsin" has death date "2024"
- **THEN** "Dsin" counts as deceased

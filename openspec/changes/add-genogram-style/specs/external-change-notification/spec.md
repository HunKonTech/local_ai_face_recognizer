# Spec Delta

## MODIFIED Requirements

### Requirement: Record family-data writes per process
Every insert, update and delete that an app process makes to persons, relationships, custom field definitions, custom field values, saved tree views or pet data SHALL be recorded with the table, the row identifier and an identifier of the writing process.

#### Scenario: Person renamed
- **WHEN** process A renames person 12
- **THEN** a change entry exists for the persons table, row 12, written by process A

#### Scenario: Unwatched table
- **WHEN** process A assigns a face to a person without changing the person row
- **THEN** no change entry is recorded for that write

#### Scenario: Pet edited
- **WHEN** process A changes the death date of pet object 7
- **THEN** a change entry exists for the pet data of object 7, written by process A

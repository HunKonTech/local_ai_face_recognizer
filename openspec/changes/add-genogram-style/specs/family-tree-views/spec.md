# Spec Delta

## ADDED Requirements

### Requirement: Genogram display options
A view SHALL carry a render style (boxes or genogram, default boxes), an index person (default none, meaning the root), a show-gender-identity option (default off) and a show-pets option (default off). In the Face-Local tree tab the same options SHALL be available and remembered between runs.

#### Scenario: Defaults
- **WHEN** a new view is created
- **THEN** it uses boxes style, the root as index person, and shows neither gender identity nor pets

#### Scenario: Face-Local remembers
- **WHEN** the user switches the Face-Local tree tab to genogram style and restarts Face-Local
- **THEN** the tree tab opens in genogram style

### Requirement: Choose the index person
The user SHALL be able to make any visible person the index person from the tree's context menu, and to reset the index person to the root. If the index person is not visible or no longer exists, the root SHALL carry the marker.

#### Scenario: Pick index person
- **WHEN** the user chooses "Set as index person" on person A
- **THEN** A carries the index marker and the previous index person does not

#### Scenario: Index person hidden
- **WHEN** the index person is hidden in the view
- **THEN** the root carries the index marker

## MODIFIED Requirements

### Requirement: Save and load views
Views SHALL be saved in the database under a unique name, capturing the root, collapsed, hidden and floating persons, the field list, per-person overrides and display options, including the render style, index person and the gender-identity and pet display options. Loading a view SHALL restore that state on current data. Views SHALL be renamable, duplicable and deletable.

#### Scenario: Round trip
- **WHEN** the user saves a view "Nagyszülők", closes Tree Studio, reopens it and loads "Nagyszülők"
- **THEN** the same persons are collapsed, hidden and floating, and the same fields are shown

#### Scenario: Person deleted since save
- **WHEN** a hidden person of a saved view was deleted in Face-Local and the view is loaded
- **THEN** the view loads and the deleted person is ignored

#### Scenario: Genogram options round trip
- **WHEN** a view in genogram style with index person A and pets shown is saved and loaded again
- **THEN** it is drawn in genogram style, A carries the index marker and pets are shown

#### Scenario: View saved before this change
- **WHEN** a view saved before genogram options existed is loaded
- **THEN** it opens in boxes style with the root as index person and without gender identity or pets

### Requirement: Exchange views as JSON files
A view SHALL be exportable to a JSON file and importable from one. Each referenced person SHALL carry identifying data (id, name, family codes, birth date). On import, persons SHALL be matched by id when that data agrees, otherwise by the identifying data, and unmatched references SHALL be reported and dropped. The index person SHALL be exported and matched like other referenced persons.

#### Scenario: Import in same database
- **WHEN** a view exported to JSON is imported into the same database
- **THEN** the imported view equals the original

#### Scenario: Import with unknown persons
- **WHEN** a JSON view references 2 persons that do not exist in the database
- **THEN** the import succeeds and reports the 2 unmatched persons

#### Scenario: Unknown index person
- **WHEN** a JSON view's index person cannot be matched on import
- **THEN** the import succeeds, reports it, and the view uses the root as index person

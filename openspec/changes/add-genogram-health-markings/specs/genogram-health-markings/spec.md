# Spec Delta

## Purpose

Records persons' health conditions in a fixed but extensible catalog and shows them as the medical layer of a genogram, while keeping this sensitive data hidden and out of shared files unless the user deliberately includes it.

## ADDED Requirements

### Requirement: Condition catalog
The system SHALL keep a catalog of health conditions, each with English and Hungarian names, a colour and an area (illness or substance). It SHALL contain the 22 built-in categories of the genogram legend; substance use and alcohol SHALL be in the substance area, all others in the illness area.

#### Scenario: Built-ins present
- **WHEN** a new database is opened
- **THEN** the catalog lists cardiac, cancer, diabetes, mental health, substance use, alcohol, neurological, respiratory, autoimmune, genetic, reproductive, anxiety, bipolar, depression, PTSD, other, OCD, ADHD, eating disorder, schizophrenia, trauma and learning disorder, each with a colour and an area

#### Scenario: Areas
- **WHEN** the built-in catalog is listed
- **THEN** only substance use and alcohol are in the substance area

### Requirement: Own conditions
The user SHALL be able to add own conditions with a name, colour and area, and rename, recolour or delete them. Built-in conditions SHALL NOT be deletable. A condition assigned to any person SHALL NOT be deletable.

#### Scenario: Add own condition
- **WHEN** the user adds "Migraine" with colour teal in the illness area
- **THEN** it can be assigned to persons and is drawn in teal on the left half

#### Scenario: In use
- **WHEN** the user deletes an own condition assigned to a person
- **THEN** the deletion is refused with a message

### Requirement: Person conditions
A person SHALL be able to have several conditions, each at most once, with a status (active, suspected, remission), an optional onset date and an optional note. The person editor SHALL have a Health section to add, change and remove them.

#### Scenario: Two conditions
- **WHEN** the user gives person A diabetes (active) and depression (suspected, onset 2010)
- **THEN** both are stored for A with their status and onset

### Requirement: Health layer visibility
Each view SHALL have a health layer setting, off by default, and a drawing style, classic by default. Health markings SHALL be drawn only when the layer is on.

#### Scenario: Default hidden
- **WHEN** person A has conditions and a new view is opened
- **THEN** no health marking is drawn

### Requirement: Classic drawing
In genogram style with the classic style, illness conditions SHALL fill the symbol's left half and substance conditions the bottom half (both: three quarters), in the colour of the person's first such condition. Suspected conditions SHALL be hatched instead of solid. Remission SHALL be drawn as the bottom-left quarter with a vertical line for illness and a horizontal line for substance.

#### Scenario: Illness and substance
- **WHEN** A has cardiac (active) and alcohol (active) and the health layer is on
- **THEN** A's symbol has a red left half and a brown bottom half

#### Scenario: Suspected
- **WHEN** A's only condition is depression with status suspected
- **THEN** the left half is hatched in the depression colour

### Requirement: Quadrant drawing
With the quadrant style, each condition SHALL fill one corner of the symbol in its own colour, in the order assigned, up to four; further conditions SHALL be indicated by a small "+n" mark. Suspected conditions SHALL be hatched.

#### Scenario: Three conditions
- **WHEN** A has three conditions and the style is quadrants
- **THEN** three corners of A's symbol are filled in the three colours

### Requirement: Health markings in boxes style
In boxes style, a person's conditions SHALL be shown as small coloured dots in the box when the health layer is on.

#### Scenario: Dots
- **WHEN** the tree is in boxes style, the layer is on and A has two conditions
- **THEN** A's box shows two dots in the two condition colours

### Requirement: Health data stays out of view files
The view JSON export SHALL NOT contain any person's health conditions; it MAY contain the health layer setting.

#### Scenario: JSON export
- **WHEN** a view with the health layer on is exported to JSON
- **THEN** the file contains no condition names, statuses or onset dates

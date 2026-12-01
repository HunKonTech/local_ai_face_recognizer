# Spec Delta

## Purpose

Records pregnancies and their outcomes (ongoing, miscarriage, abortion, stillbirth) apart from persons and draws them among the siblings, keeping this sensitive information hidden and out of shared files unless the user includes it.

## ADDED Requirements

### Requirement: Birth event records
The user SHALL be able to record a birth event with an outcome (pregnancy, miscarriage, abortion, stillbirth) and optional mother, father, date, sex, gestation weeks and note. At least one parent SHALL be given. Birth events SHALL NOT appear as persons in person lists, search or face assignment. Deleting a parent SHALL keep the event if the other parent remains, else delete it.

#### Scenario: Miscarriage
- **WHEN** the user records a miscarriage in 1958 for mother M and father F
- **THEN** the event is stored and no new person appears in the persons list

#### Scenario: No parent
- **WHEN** the user tries to save an event without mother and father
- **THEN** saving is refused with a message

### Requirement: Stillbirth linked to a person
A stillbirth event MAY reference an existing person. That person SHALL then be drawn half-size with an X, and the event SHALL NOT be drawn separately.

#### Scenario: Named stillborn child
- **WHEN** a stillbirth event of M and F references person S
- **THEN** S is drawn half-size with an X under M and F, and no extra event symbol appears

### Requirement: Birth event drawing
When birth events are shown, each event SHALL hang from its parents' couple line (or single parent) among the children, ordered by date with undated events last: pregnancy as a triangle, miscarriage as a small filled circle at the end of a short line, abortion as a small X, stillbirth as a half-size symbol by sex with an X. Events SHALL NOT increase generation row heights.

#### Scenario: Order among siblings
- **WHEN** M and F have children born 1955 and 1962 and a miscarriage in 1958
- **THEN** the miscarriage mark is drawn between the two children

### Requirement: Birth events hidden by default
Each view SHALL have a birth-events setting, off by default. When off, no event SHALL be drawn and no stillbirth person SHALL be marked.

#### Scenario: Default
- **WHEN** a new view of a family with recorded events is opened
- **THEN** no event mark is drawn

### Requirement: Editing birth events
The relationship editor SHALL list a person's birth events (as mother or father) and let the user add, edit and delete them, and the couple details dialog SHALL offer "Add birth event" for the couple.

#### Scenario: Add from couple
- **WHEN** the user chooses "Add birth event" on the M–F couple and saves an abortion
- **THEN** the event is stored with M and F as parents

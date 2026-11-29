# Spec Delta

## Purpose

Draws a family tree in standard genogram notation (symbols for persons, styled lines for couples and children) as an alternative to photo boxes, identically in Face-Local and Tree Studio.

## ADDED Requirements

### Requirement: Selectable render style
A tree SHALL be drawable in two styles: `boxes` (photo boxes, today's look) and `genogram` (symbols). The style SHALL be selectable in the Face-Local tree tab and in Tree Studio, and both apps SHALL draw the same data identically in a given style. Layout rules (generations, collapse, hidden and floating persons) SHALL apply in both styles.

#### Scenario: Switch to genogram
- **WHEN** the user selects the genogram style for a tree with 12 visible persons
- **THEN** the same 12 persons are drawn as symbols in the same generation rows, without photos

#### Scenario: Same drawing in both apps
- **WHEN** the same root and options are shown in genogram style in Face-Local and in Tree Studio
- **THEN** both show the same symbols, markers and line styles

### Requirement: Person symbol by gender
In genogram style a person SHALL be drawn as a square when male, a circle when female and a diamond when gender is not set. When the view shows gender identity and the person has one, the symbol SHALL follow the identity instead: trans male = square with a small circle inside, trans female = circle with a small square inside, nonbinary = arch with a flat base, intersex = circle with a vertical line, other = diamond with a question mark.

#### Scenario: Binary gender
- **WHEN** person A is female and has no gender identity
- **THEN** A is drawn as a circle

#### Scenario: Identity hidden by default
- **WHEN** person B is male with gender identity `trans_female` and the view does not show gender identity
- **THEN** B is drawn as a square

#### Scenario: Identity shown
- **WHEN** the same view enables showing gender identity
- **THEN** B is drawn as a circle with a small square inside

### Requirement: Labels below the symbol
In genogram style the name and the view's displayed fields SHALL be drawn below the symbol, centred on it. Within a generation row, every label block SHALL reserve the height of the tallest block in that row, so rows SHALL NOT overlap.

#### Scenario: Different field counts
- **WHEN** person A shows 3 lines and person B in the same row shows 1 line
- **THEN** both symbols are on one horizontal line and the next row starts below A's label block

### Requirement: Deceased marker
A deceased person SHALL be marked in both styles: in genogram style with an X across the symbol, in boxes style with a cross marker. When the age at death is known from birth and death years, the genogram symbol SHALL show the age inside and the X SHALL shrink to corner marks.

#### Scenario: Deceased without date
- **WHEN** person A is flagged deceased with no death date
- **THEN** A's symbol shows an X across it

#### Scenario: Age at death
- **WHEN** person B was born in 1920 and died in 1994
- **THEN** B's symbol shows 74 inside with corner marks instead of a full X

### Requirement: Index person marker
The view's index person SHALL be drawn with an outer ring around the symbol in genogram style and with a heavy frame in boxes style. Exactly one person SHALL carry the marker when the index person is visible.

#### Scenario: Index is the root by default
- **WHEN** a view rooted at person R has no index person chosen
- **THEN** R carries the index marker

### Requirement: Couple line styles
The line between partners SHALL be drawn by couple status: dating = thin dashed; cohabiting = dashed; engaged = dotted; married = solid; partnership = thick solid; unknown = grey dotted with a question mark; physical separation = dashed with one slash; legal separation = solid with one slash; divorced = two slashes; remarried = two slashes crossed by a reverse slash; annulled = two slashes and an X; widowed = X on the line.

#### Scenario: Divorced couple
- **WHEN** a spouse relationship has status divorced
- **THEN** the couple line is solid with two slashes across it

#### Scenario: Status not set
- **WHEN** a spouse relationship has no status
- **THEN** the couple line is drawn as married (solid)

### Requirement: Affair and coercion line styles
Affair-related couple statuses SHALL be drawn in pink: affair = dashed; affair ended in separation = dashed with one slash; affair ended = dashed with two slashes; affair within marriage = a married line with a pink dashed line beside it; one-night = sparse dots. Rape SHALL be drawn as a red line with a thick X.

#### Scenario: Affair within marriage
- **WHEN** a spouse relationship has status affair_married
- **THEN** a solid line is drawn with a parallel pink dashed line

### Requirement: Parent-child line styles
The line from parents to a child SHALL be drawn by parent–child kind: biological = solid; adopted = solid and dotted side by side; foster = dotted; step = dash-dot; surrogate, sperm donor and egg donor = dashed with an "S", "SD" or "ED" tag. When a child's two parents have different kinds, each parent's segment SHALL use its own kind.

#### Scenario: Adopted child
- **WHEN** both parents' relationships to child C have kind adopted
- **THEN** C's descent line is a solid and a dotted line side by side

#### Scenario: Kind not set
- **WHEN** a parent–child relationship has no kind
- **THEN** the line is solid (biological)

### Requirement: Line styles in boxes style
Couple and parent–child line styles SHALL also apply in boxes style, so the type of a relationship is visible without switching style.

#### Scenario: Foster child in boxes
- **WHEN** the tree is in boxes style and child C is fostered
- **THEN** C's descent line is dotted

### Requirement: Pets on the tree
When the view shows pets, every pet linked to a visible person as owner or family SHALL be drawn beside that person as a dotted-outline diamond joined to the owner by a dotted line, with the pet's name below. A deceased pet SHALL carry an X. Pets SHALL NOT change the generation layout. Pets SHALL be hidden by default.

#### Scenario: Pet shown
- **WHEN** pet "Dsin" is linked to Pósa Jenő as owner and the view shows pets
- **THEN** a dotted diamond labelled "Dsin" is drawn beside Pósa Jenő with a dotted line to Pósa Jenő

#### Scenario: Pet with two owners
- **WHEN** a pet is linked to two visible persons
- **THEN** it is drawn once, beside the first owner, with dotted lines to both

#### Scenario: Default
- **WHEN** a new view is opened
- **THEN** no pets are drawn

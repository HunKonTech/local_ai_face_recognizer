# Spec Delta

## Purpose

Records how two people relate emotionally (close, conflicted, cut off, abusive, ...) and how that changes over time, and draws it as the emotional layer of the family tree in both apps.

## ADDED Requirements

### Requirement: Emotional link records
The user SHALL be able to record an emotional link between any two different persons, with a type from the emotional type catalog, an optional start date, an optional end date and an optional note. A pair SHALL be able to have several emotional links, including of the same type in different periods. Deleting a person SHALL delete their emotional links.

#### Scenario: Change over time
- **WHEN** the user records A–B "close" from 1990 to 2000 and A–B "cutoff" from 2000
- **THEN** both links are stored for the pair A–B

#### Scenario: No self link
- **WHEN** the user tries to record an emotional link from A to A
- **THEN** the link is rejected

### Requirement: Emotional type catalog
The type catalog SHALL contain the 40 emotional types of the genogram notation in six groups (standard, extended, positive, hostility and violence, abuse and control, attention), each type with an English and a Hungarian name. The full list is in design.md.

#### Scenario: Standard group first
- **WHEN** the user opens the type picker
- **THEN** the standard group is listed first and every group shows its types with localized names

#### Scenario: Complete catalog
- **WHEN** the catalog is counted
- **THEN** it has 14 standard, 2 extended, 6 positive, 10 hostility and violence, 5 abuse and control and 3 attention types

### Requirement: Directed types
Types that the notation draws with an arrow (abuse, neglect, focus, caretaker, limerence, manipulative, controlling, jealous, admirer, influence) SHALL be directed: the link's second person is the one affected and the arrow SHALL point to them. Undirected types SHALL have no arrow and SHALL mean the same whichever person is first.

#### Scenario: Arrow direction
- **WHEN** an emotional link of type controlling is recorded from A to B
- **THEN** the drawn line ends in an arrow at B

### Requirement: Emotional line drawing
Each type SHALL be drawn with its notation style (line count, pattern, colour, zig-zag, arrow head, middle mark) between the two persons, above the family lines, without changing the layout, in both the boxes and the genogram render style. Several links of one pair SHALL be drawn as separate, slightly curved lines. Links to persons not on the chart SHALL NOT be drawn.

#### Scenario: Boxes style
- **WHEN** the tree is in boxes style, emotional lines are shown and A–B is close
- **THEN** a double line is drawn between A's and B's boxes

#### Scenario: Conflict line
- **WHEN** A and B have an emotional link of type conflict and emotional lines are shown
- **THEN** a red double dashed line is drawn between A and B and every person keeps their position

#### Scenario: Person off the chart
- **WHEN** A is on the chart and B is hidden
- **THEN** A's link to B is not drawn

### Requirement: Emotional line visibility
Each view SHALL have an emotional-line setting: off, all types, or a chosen set of groups or types. The default SHALL be off. The setting SHALL be available in the Face-Local tree tab and in Tree Studio.

#### Scenario: Default
- **WHEN** a new view is opened
- **THEN** no emotional line is drawn

#### Scenario: Group filter
- **WHEN** the view shows only the positive group, A–B is harmony and A–C is hostile
- **THEN** the A–B line is drawn and the A–C line is not

### Requirement: Year filter
A view SHALL have an optional year. When set, only emotional links whose period contains that year SHALL be drawn; a missing start date counts as valid from always and a missing end date as valid until now.

#### Scenario: Only 1995
- **WHEN** A–B is close 1990–2000 and cutoff from 2000, and the view year is 1995
- **THEN** only the close line is drawn

### Requirement: Editing emotional links
From a person's context menu and from the relationship editor the user SHALL open a list of that person's emotional links and add, edit and delete them. The type picker SHALL preview the line style of each type.

#### Scenario: Add from the tree
- **WHEN** the user opens "Emotional links" on A, adds close to B and saves
- **THEN** the A–B link is stored and drawn when emotional lines are shown

### Requirement: Connect persons by dragging
In both apps and both render styles, pressing on a person and dragging SHALL draw a rubber-band line that follows the pointer; releasing over another person SHALL open a menu offering an emotional link (with the type picker), an acquaintance, and the family relationships parent, child, spouse and sibling (sibling only when the target has parents). Releasing elsewhere or pressing Escape SHALL cancel. Dragging that starts on empty space SHALL keep panning the view.

#### Scenario: Drag to create an emotional link
- **WHEN** the user drags from A to B, releases, chooses "Emotional link" and picks conflict
- **THEN** an A–B conflict link is stored and drawn when emotional lines are shown

#### Scenario: Drag to create a spouse
- **WHEN** the user drags from A to B and chooses spouse
- **THEN** a spouse relationship A–B is stored and the tree redraws

#### Scenario: Cancel
- **WHEN** the user drags from A and releases over empty space
- **THEN** nothing is stored and the rubber-band line disappears

#### Scenario: Panning unchanged
- **WHEN** the user drags starting on empty space
- **THEN** the view pans as before

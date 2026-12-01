# Spec Delta

## ADDED Requirements

### Requirement: Explicit acquaintances in friend modes
The friend display modes SHALL also cover explicit acquaintance links: in everyone mode every visible person's acquaintances SHALL be drawn, in selected mode those of the chosen anchors. An explicit acquaintance not on the chart SHALL be placed like a code-derived friend, near their first visible anchor.

#### Scenario: Explicit acquaintance shown
- **WHEN** A–B is recorded as colleagues, B is not in the family and friend mode is everyone
- **THEN** B appears next to A with a dashed line to A

### Requirement: Create an acquaintance from the tree
Tree Studio's drop menu SHALL offer "acquaintance" besides parent, child, spouse and sibling, and the person context menu of both apps SHALL offer "Add acquaintance". Creating one SHALL ask for an optional context and SHALL offer a checkbox, only when the anchor has a family code, to also append a friend family code (anchor code plus friend marker) to the acquaintance's codes.

#### Scenario: Drop as acquaintance with code
- **WHEN** the user drops F on A (code `C81`), chooses acquaintance, context friend, and ticks the code checkbox
- **THEN** an A–F acquaintance with context friend is stored and F's family code gains `C81B`

#### Scenario: Anchor without code
- **WHEN** the anchor has no family code
- **THEN** the code checkbox is not offered

## MODIFIED Requirements

### Requirement: Placement of friends
A friend already on the chart SHALL be connected at their existing position. A friend not on the chart SHALL be shown once, in the nearest free spot around their first visible anchor — on any side and at any height, not bound to the generation rows — with dashed lines to every visible anchor whose friends are drawn. A placed friend SHALL NOT overlap any other box, symbol, label or friend, and showing friends SHALL NOT move any family member.

#### Scenario: Friend is a family member
- **WHEN** friend F of A is already on the chart as a family member
- **THEN** no second F box appears and the dashed line connects the existing boxes

#### Scenario: Shared friend not in the family
- **WHEN** F is a friend of A and B, F is not otherwise on the chart, and both A's and B's friends are drawn
- **THEN** one F box appears near A with dashed lines to A and B

#### Scenario: Family layout unchanged
- **WHEN** friend mode is switched from off to everyone
- **THEN** every family member keeps exactly the position it had with friends off

#### Scenario: No overlap in a crowded row
- **WHEN** A's spouse and siblings sit directly left and right of A and A has three friends off the chart
- **THEN** the three friends are placed in free space around A (for example above or below between the rows), none of them covering another box or label

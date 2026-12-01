# Spec Delta

## ADDED Requirements

### Requirement: Record writes to link tables
Inserts, updates and deletes of emotional links and acquaintance links SHALL be recorded and detected by other app processes like writes to relationships.

#### Scenario: Link added in Tree Studio
- **WHEN** Tree Studio adds an emotional link while Face-Local is open
- **THEN** Face-Local detects a relationship change on activation

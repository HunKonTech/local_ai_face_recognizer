# Spec Delta

## ADDED Requirements

### Requirement: Record writes to family context tables
Inserts, updates and deletes of birth events, twin sets and members, backgrounds and person backgrounds, households and household members SHALL be recorded and detected by other app processes.

#### Scenario: Household added in Tree Studio
- **WHEN** Tree Studio adds a household while Face-Local is open
- **THEN** Face-Local detects the change on activation and can refresh the tree

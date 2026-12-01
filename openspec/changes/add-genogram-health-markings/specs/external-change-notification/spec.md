# Spec Delta

## ADDED Requirements

### Requirement: Record writes to health tables
Inserts, updates and deletes of person conditions and of the condition catalog SHALL be recorded and detected by other app processes like person writes.

#### Scenario: Condition added in Face-Local
- **WHEN** Face-Local adds a condition to person 12 while Tree Studio is open
- **THEN** Tree Studio detects a person change on activation

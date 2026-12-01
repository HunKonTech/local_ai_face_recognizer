# Spec Delta

## ADDED Requirements

### Requirement: Emotional options in views
A saved view and its JSON export SHALL include the emotional-line setting and the year filter. Views saved before these options existed SHALL load with emotional lines off and no year filter.

#### Scenario: Round trip
- **WHEN** a view showing only the positive emotional group with year 1995 is saved and loaded
- **THEN** it shows the positive group for 1995

#### Scenario: Old view
- **WHEN** a view saved before this change is loaded
- **THEN** emotional lines are off and no year filter is set

### Requirement: Face-Local remembers emotional options
The Face-Local tree tab SHALL offer the emotional-line setting and the year filter and SHALL remember them between runs.

#### Scenario: Restart
- **WHEN** the user turns on all emotional lines in the tree tab and restarts Face-Local
- **THEN** emotional lines are still shown

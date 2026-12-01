# Spec Delta

## ADDED Requirements

### Requirement: Birth events option in export
The export dialog SHALL offer "Include birth events", off by default and independent of the view's setting. When off, exported images SHALL contain no birth event marks or stillbirth markers, and the view JSON SHALL never contain birth event data.

#### Scenario: Shown on screen, not exported
- **WHEN** birth events are shown in the view and the user exports with the option off
- **THEN** the image contains no birth event marks and the screen still shows them afterwards

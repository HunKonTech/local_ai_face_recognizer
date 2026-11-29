# Spec Delta

## ADDED Requirements

### Requirement: Export in the current render style
Export SHALL use the chart's current render style. In genogram style the image SHALL contain the symbols, markers, labels and line styles as shown on screen, and pets when they are shown. In SVG, symbols, markers and line patterns SHALL be vector elements.

#### Scenario: Genogram PNG
- **WHEN** a chart in genogram style is exported to PNG
- **THEN** the image shows symbols instead of photo boxes, with the same deceased and index markers as on screen

#### Scenario: Genogram SVG
- **WHEN** a chart in genogram style with a divorced couple is exported to SVG
- **THEN** the couple line and its two slashes are vector paths in the file

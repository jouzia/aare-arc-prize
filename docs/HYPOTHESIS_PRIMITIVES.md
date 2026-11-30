# Hypothesis primitive layer

The primitive layer provides small, deterministic grid transformations as building
blocks for rule hypotheses. It is not a rule solver and does not infer operations.

## Available operations

- Rotation: clockwise, counterclockwise, half-turn
- Reflection: horizontal, vertical
- Recolour: explicit colour mapping
- Crop: nonzero-cell bounding box (all-zero grids remain unchanged)
- Translation: fixed-dimension shift with configurable fill

## Constraints and design

- ARC grid values are validated as integers in the range 0–9; booleans are rejected.
- Input grids are not mutated.
- Operations are deterministic and have no task-specific assumptions.
- The crop operation treats zero as background by definition; hypotheses requiring
  another background should use a separately designed primitive.
- Translation retains the original dimensions and discards cells shifted beyond
  the boundary.

## Research boundary

These operations are hypothesis components only. Applying a primitive to a
training input is not evidence that a task's rule has been identified. Candidate
compositions must be evaluated across every demonstration, inspected for
ambiguities and false positives, and reported with evidence status unchanged
until an explicit audit is performed.

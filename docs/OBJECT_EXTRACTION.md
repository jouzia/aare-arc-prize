# Object extraction

Phase 11 introduces deterministic connected-component segmentation for ARC grids.

- Components are same-colour and exclude a configurable background colour (default 0).
- Connectivity is explicitly selected as 4-neighbour or 8-neighbour.
- Each object reports its colour, sorted absolute cell coordinates, size, inclusive bounding box, height/width, and a background-filled local grid.
- Results are deterministically sorted.
- `object_mask` creates a full-grid view retaining selected cells.

These utilities describe objects; they do not infer transformations or establish task-solving performance. Connectivity and background assumptions are explicit because ARC tasks may use different conventions.

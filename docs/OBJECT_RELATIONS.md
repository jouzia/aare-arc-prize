# Pairwise object relations

Phase 12 provides deterministic pairwise descriptors for segmented objects:
- relative direction based on bounding-box centre comparisons
- colour equality and size comparison
- row/column alignment and bounding-box overlap
- bounding-box interval gaps
- minimum cell Manhattan distance and a strict touching indicator (distance 1)

`describe_grid_relations` combines extraction and relation computation. Pair relations are ordered and directed, so A-to-B and B-to-A entries are both emitted. These features are descriptive, not inferred rules; they do not establish generalization or task accuracy. The definitions are geometric conventions and may not correspond to the intended ARC rule.

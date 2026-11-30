"""Deterministic pairwise spatial and structural relations between ARC objects."""
from .objects import extract_objects


def _bbox_overlap(a, b):
    ar0, ac0, ar1, ac1 = a["bbox"]
    br0, bc0, br1, bc1 = b["bbox"]
    return ar0 <= br1 and br0 <= ar1 and ac0 <= bc1 and bc0 <= ac1


def _interval_gap(a0, a1, b0, b1):
    if a1 < b0:
        return b0 - a1
    if b1 < a0:
        return a0 - b1
    return 0


def pair_relations(objects):
    """Return ordered pairwise relations; object indexes follow supplied order."""
    if not isinstance(objects, list):
        raise ValueError("objects must be a list")
    relations = []
    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if i == j:
                continue
            ar0, ac0, ar1, ac1 = a["bbox"]
            br0, bc0, br1, bc1 = b["bbox"]
            row_gap = _interval_gap(ar0, ar1, br0, br1)
            col_gap = _interval_gap(ac0, ac1, bc0, bc1)
            row_center2 = (ar0 + ar1) - (br0 + br1)
            col_center2 = (ac0 + ac1) - (bc0 + bc1)
            direction = []
            if row_center2 < 0:
                direction.append("below")
            elif row_center2 > 0:
                direction.append("above")
            if col_center2 < 0:
                direction.append("right")
            elif col_center2 > 0:
                direction.append("left")
            cell_distance = min(
                abs(x[0] - y[0]) + abs(x[1] - y[1])
                for x in a["cells"] for y in b["cells"]
            )
            relations.append({
                "object_a": i, "object_b": j,
                "same_colour": a["colour"] == b["colour"],
                "size_relation": "equal" if a["size"] == b["size"] else ("larger" if a["size"] > b["size"] else "smaller"),
                "direction": direction or ["overlapping_centres"],
                "row_aligned": (ar0 == br0 or ar1 == br1 or (ar0 <= br1 and br0 <= ar1)),
                "column_aligned": (ac0 == bc0 or ac1 == bc1 or (ac0 <= bc1 and bc0 <= ac1)),
                "bbox_overlap": _bbox_overlap(a, b),
                "bbox_row_gap": row_gap, "bbox_column_gap": col_gap,
                "cell_manhattan_distance": cell_distance,
                "touching": cell_distance == 1,
            })
    return relations


def describe_grid_relations(grid, background=0, connectivity=4):
    """Extract objects and their pairwise relations for one grid."""
    objects = extract_objects(grid, background=background, connectivity=connectivity)
    return {"object_count": len(objects), "objects": objects, "relations": pair_relations(objects)}

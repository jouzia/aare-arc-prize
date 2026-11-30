"""Bounded object-selection rule candidates with training demonstration audits.

This module proposes simple object selectors and reconstructs output grids by
retaining selected input-object cells. It is a narrow baseline, not ARC generality.
"""
from collections import Counter
from .objects import extract_objects
from .evaluator import evaluate, validate_grid


SELECTORS = ("largest", "smallest", "topmost", "bottommost", "leftmost", "rightmost", "most_common_colour", "least_common_colour")


def select_objects(objects, selector):
    if selector not in SELECTORS:
        raise ValueError(f"Unknown selector: {selector}")
    if not objects:
        return []
    if selector in ("largest", "smallest"):
        sizes = [o["size"] for o in objects]
        target = max(sizes) if selector == "largest" else min(sizes)
        return [i for i, o in enumerate(objects) if o["size"] == target]
    if selector in ("topmost", "bottommost", "leftmost", "rightmost"):
        key_map = {"topmost": 0, "bottommost": 2, "leftmost": 1, "rightmost": 3}
        key_index = key_map[selector]
        coords = [o["bbox"][key_index] for o in objects]
        target = min(coords) if selector in ("topmost", "leftmost") else max(coords)
        return [i for i, o in enumerate(objects) if o["bbox"][key_index] == target]
    counts = Counter(o["colour"] for o in objects)
    colour_counts = {colour: counts[colour] for colour in counts}
    target_count = max(counts.values()) if selector == "most_common_colour" else min(counts.values())
    selected_colours = {colour for colour, count in counts.items() if count == target_count}
    return [i for i, o in enumerate(objects) if o["colour"] in selected_colours]


def apply_selector(grid, selector, background=0, connectivity=4):
    grid = validate_grid(grid)
    objects = extract_objects(grid, background=background, connectivity=connectivity)
    indices = select_objects(objects, selector)
    selected_cells = {cell for i in indices for cell in objects[i]["cells"]}
    return [[grid[r][c] if (r, c) in selected_cells else background for c in range(len(grid[0]))] for r in range(len(grid))]


def audit_selector(selector, demonstrations, background=0, connectivity=4):
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    results = []
    for i, pair in enumerate(demonstrations):
        prediction = apply_selector(pair["input"], selector, background, connectivity)
        metrics = evaluate(prediction, pair["output"])
        results.append({"demonstration": i, "exact": metrics.exact, "mismatch_count": metrics.mismatch_count, "accuracy": metrics.accuracy, "prediction": prediction})
    return {"rule": f"select_{selector}", "selector": selector, "demonstration_count": len(results), "exact_demonstrations": sum(x["exact"] for x in results), "all_exact": all(x["exact"] for x in results), "mean_accuracy": sum(x["accuracy"] for x in results)/len(results), "results": results, "evidence_status": "hypothesis", "split": "training_demonstrations"}


def search_selectors(demonstrations, background=0, connectivity=4):
    audits = [audit_selector(selector, demonstrations, background, connectivity) for selector in SELECTORS]
    audits.sort(key=lambda x: (-x["exact_demonstrations"], -x["mean_accuracy"], x["rule"]))
    return audits

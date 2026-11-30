"""Bounded object action hypotheses audited on supplied demonstrations.

Selectors come from object_rules; actions transform selected components only.
This is a small candidate family, not a general ARC solver.
"""
from .objects import extract_objects
from .object_rules import SELECTORS, select_objects
from .evaluator import evaluate, validate_grid

ACTIONS = ("retain", "erase", "recolour_1", "recolour_2", "recolour_3",
           "recolour_4", "recolour_5", "recolour_6", "recolour_7",
           "recolour_8", "recolour_9")


def apply_object_action(grid, selector, action, background=0, connectivity=4):
    grid = validate_grid(grid)
    if selector not in SELECTORS:
        raise ValueError(f"Unknown selector: {selector}")
    if action not in ACTIONS:
        raise ValueError(f"Unknown action: {action}")
    objects = extract_objects(grid, background=background, connectivity=connectivity)
    indices = select_objects(objects, selector)
    selected = {cell for i in indices for cell in objects[i]["cells"]}
    result = [[background for _ in row] for row in grid]
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            if (r, c) not in selected:
                result[r][c] = value
            elif action == "retain":
                result[r][c] = value
            elif action == "erase":
                result[r][c] = background
            else:
                result[r][c] = int(action.split("_")[1])
    return result


def audit_object_action(selector, action, demonstrations, background=0, connectivity=4):
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    results = []
    for i, pair in enumerate(demonstrations):
        prediction = apply_object_action(pair["input"], selector, action, background, connectivity)
        metrics = evaluate(prediction, pair["output"])
        results.append({"demonstration": i, "exact": metrics.exact,
                       "mismatch_count": metrics.mismatch_count,
                       "accuracy": metrics.accuracy, "prediction": prediction})
    return {"rule": f"{selector}:{action}", "selector": selector, "action": action,
            "demonstration_count": len(results),
            "exact_demonstrations": sum(x["exact"] for x in results),
            "all_exact": all(x["exact"] for x in results),
            "mean_accuracy": sum(x["accuracy"] for x in results)/len(results),
            "results": results, "evidence_status": "hypothesis",
            "split": "training_demonstrations"}


def search_object_actions(demonstrations, background=0, connectivity=4):
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    candidates = [audit_object_action(s, a, demonstrations, background, connectivity)
                  for s in SELECTORS for a in ACTIONS]
    candidates.sort(key=lambda x: (-x["exact_demonstrations"], -x["mean_accuracy"],
                                  x["rule"]))
    return candidates

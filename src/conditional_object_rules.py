"""Conditional object action candidates using simple grid-wide object features.

Rules condition on object count, colour diversity, or object size extrema.
Selectors/actions remain bounded and audit only supplied demonstrations.
"""
from .objects import extract_objects
from .object_rules import SELECTORS, select_objects
from .object_action_rules import ACTIONS, apply_object_action
from .evaluator import evaluate, validate_grid

CONDITIONS = ("object_count_1", "object_count_2", "object_count_3",
              "object_count_4", "multiple_objects", "single_object",
              "multiple_colours", "single_colour")


def condition_matches(grid, condition, background=0, connectivity=4):
    grid = validate_grid(grid)
    objects = extract_objects(grid, background, connectivity)
    colours = {obj["colour"] for obj in objects}
    n = len(objects)
    if condition.startswith("object_count_"):
        return n == int(condition.rsplit("_", 1)[1])
    if condition == "multiple_objects": return n > 1
    if condition == "single_object": return n == 1
    if condition == "multiple_colours": return len(colours) > 1
    if condition == "single_colour": return len(colours) == 1 and n > 0
    raise ValueError(f"Unknown condition: {condition}")


def apply_conditional_action(grid, condition, selector, action, background=0, connectivity=4):
    grid = validate_grid(grid)
    if condition not in CONDITIONS: raise ValueError(f"Unknown condition: {condition}")
    if selector not in SELECTORS: raise ValueError(f"Unknown selector: {selector}")
    if action not in ACTIONS: raise ValueError(f"Unknown action: {action}")
    if condition_matches(grid, condition, background, connectivity):
        return apply_object_action(grid, selector, action, background, connectivity)
    return [row[:] for row in grid]


def audit_conditional_rule(condition, selector, action, demonstrations, background=0, connectivity=4):
    if not demonstrations: raise ValueError("At least one demonstration is required")
    results=[]
    for i,pair in enumerate(demonstrations):
        prediction=apply_conditional_action(pair["input"],condition,selector,action,background,connectivity)
        metrics=evaluate(prediction,pair["output"])
        results.append({"demonstration":i,"exact":metrics.exact,"mismatch_count":metrics.mismatch_count,
                        "accuracy":metrics.accuracy,"prediction":prediction,
                        "condition_triggered":condition_matches(pair["input"],condition,background,connectivity)})
    return {"rule":f"if_{condition}:{selector}:{action}","condition":condition,"selector":selector,
            "action":action,"demonstration_count":len(results),
            "exact_demonstrations":sum(r["exact"] for r in results),"all_exact":all(r["exact"] for r in results),
            "mean_accuracy":sum(r["accuracy"] for r in results)/len(results),
            "results":results,"evidence_status":"hypothesis","split":"training_demonstrations"}


def search_conditional_rules(demonstrations,background=0,connectivity=4):
    if not demonstrations: raise ValueError("At least one demonstration is required")
    audits=[audit_conditional_rule(c,s,a,demonstrations,background,connectivity)
            for c in CONDITIONS for s in SELECTORS for a in ACTIONS]
    audits.sort(key=lambda x:(-x["exact_demonstrations"],-x["mean_accuracy"],x["rule"]))
    return audits

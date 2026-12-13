"""Bounded two-step conditional object-rule composition.

Candidates are ranked on supplied demonstrations and only a bounded first-stage
beam is composed, limiting search growth. This remains hypothesis search.
"""
from .conditional_object_rules import CONDITIONS, apply_conditional_action
from .object_rules import SELECTORS
from .object_action_rules import ACTIONS
from .evaluator import evaluate, validate_grid


def _candidate(condition, selector, action):
    return {"condition": condition, "selector": selector, "action": action}


def apply_sequence(grid, sequence, background=0, connectivity=4):
    result = [row[:] for row in grid]
    for step in sequence:
        result = apply_conditional_action(
            result, step["condition"], step["selector"], step["action"],
            background, connectivity)
    return result


def audit_sequence(sequence, demonstrations, background=0, connectivity=4):
        if len(predictions) != len(demonstrations):
        raise ValueError(
            "Predictions and demonstrations must have equal lengths"
        )
    if not sequence or not demonstrations:
        raise ValueError("Sequence and demonstrations must be nonempty")
    results = []
    for i, pair in enumerate(demonstrations):
        prediction = validate_grid(apply_sequence(
            pair["input"], sequence, background, connectivity))
        target = validate_grid(pair["output"])
        dimension_mismatch = (
            len(prediction) != len(target) or len(prediction[0]) != len(target[0]))
        if dimension_mismatch:
            exact = False
            accuracy = 0.0
            mismatch_count = len(target) * len(target[0])
        else:
            metrics = evaluate(prediction, target)
            exact = metrics.exact
            accuracy = metrics.accuracy
            mismatch_count = metrics.mismatch_count
        results.append({
            "demonstration": i, "exact": exact, "accuracy": accuracy,
            "mismatch_count": mismatch_count,
            "dimension_mismatch": dimension_mismatch,
            "prediction": prediction,
        })
    return {
        "sequence": [dict(step) for step in sequence],
        "exact_demonstrations": sum(result["exact"] for result in results),
        "all_exact": all(result["exact"] for result in results),
        "mean_accuracy": sum(result["accuracy"] for result in results) / len(results),
        "dimension_mismatch_demonstrations": sum(
            result["dimension_mismatch"] for result in results),
        "input_output_shapes": [
            {
                "demonstration": index,
                "input": [len(pair["input"]), len(pair["input"][0])],
                "output": [len(pair["output"]), len(pair["output"][0])],
            }
            for index, pair in enumerate(demonstrations)
        ],
        "results": results, "evidence_status": "hypothesis",
        "split": "training_demonstrations",
    }


def search_sequences_with_diagnostics(
        demonstrations, beam_width=12, max_steps=2, background=0, connectivity=4,
        return_all_exact=False):
    """Return ranked candidates and counts exposing both beam-pruning stages."""
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or beam_width < 1:
        raise ValueError("beam_width must be positive")
    if max_steps != 2:
        raise ValueError("Currently supports exactly two steps")

    candidates = [
        _candidate(condition, selector, action)
        for condition in CONDITIONS for selector in SELECTORS for action in ACTIONS
    ]
    first = [
        audit_sequence([candidate], demonstrations, background, connectivity)
        for candidate in candidates
    ]
    first.sort(key=lambda item: (
        -item["exact_demonstrations"], -item["mean_accuracy"],
        repr(item["sequence"])))
    beam = [item["sequence"][0] for item in first[:beam_width]]

    composed = []
    for left in beam:
        for right in candidates:
            composed.append(audit_sequence(
                [left, right], demonstrations, background, connectivity))
    composed.sort(key=lambda item: (
        -item["exact_demonstrations"], -item["mean_accuracy"],
        repr(item["sequence"])))

    returned = (
        [item for item in composed if item["all_exact"]]
        if return_all_exact else composed[:beam_width]
    )
    diagnostics = {
        "beam_width": beam_width,
        "return_all_exact": bool(return_all_exact),
        "single_step_candidate_count": len(candidates),
        "first_stage_retained_count": len(beam),
        "two_step_composition_count": len(composed),
        "two_step_exact_fit_count_before_final_truncation": sum(
            item["all_exact"] for item in composed),
        "returned_candidate_count": len(returned),
        "returned_exact_fit_count": sum(item["all_exact"] for item in returned),
        "best_exact_demonstrations": (
            composed[0]["exact_demonstrations"] if composed else 0),
        "best_mean_accuracy": composed[0]["mean_accuracy"] if composed else 0.0,
        "best_candidate_dimension_mismatch_count": (
            composed[0]["dimension_mismatch_demonstrations"] if composed else 0),
        "training_input_output_shapes": (
            composed[0]["input_output_shapes"] if composed else []),
    }
    return returned, diagnostics


def search_sequences(demonstrations, beam_width=12, max_steps=2,
                     background=0, connectivity=4):
    """Compatibility wrapper returning only the ranked candidate list."""
    candidates, _ = search_sequences_with_diagnostics(
        demonstrations, beam_width, max_steps, background, connectivity)
    return candidates

"""Fold-wise rule discovery and withheld demonstration validation.

Discovery is rerun using only each fold's training demonstrations. A candidate
is applied to the held-out input only when it exactly fits every training-fold
demonstration. Object-action sequences, geometric transformations, and
grid-expansion hypotheses are considered; test records are never accessed.
"""
from .sequence_rules import search_sequences_with_diagnostics, apply_sequence
from .grid_expansion_rules import search_expansion_rules, apply_expansion_rule
from .hypothesis import search_hypotheses, Hypothesis
from .evaluator import evaluate, validate_grid


def _candidate_sort_key(candidate):
    description = candidate.get("sequence", candidate.get("rule", {}))
    return (
        -candidate["exact_demonstrations"],
        -candidate["mean_accuracy"],
        candidate.get("complexity", 1),
        repr(description),
    )


def discover_and_validate(demonstrations, beam_width=1, background=0, connectivity=4):
    """Run bounded discovery per fold, then validate an accepted candidate."""
    if not isinstance(demonstrations, list) or len(demonstrations) < 2:
        raise ValueError("At least two demonstrations are required")
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or beam_width < 1:
        raise ValueError("beam_width must be a positive integer")

    folds = []
    for held_out_index, held_out in enumerate(demonstrations):
        training = [pair for i, pair in enumerate(demonstrations) if i != held_out_index]
        sequence_candidates, sequence_diagnostics = search_sequences_with_diagnostics(
            training, beam_width=beam_width,
            background=background, connectivity=connectivity)
        expansion_candidates, expansion_diagnostics = search_expansion_rules(training)
        geometric_candidates = search_hypotheses(training, max_depth=2)
        geometric_diagnostics = {
            "candidate_count": len(geometric_candidates),
            "exact_fit_count": sum(item["all_exact"] for item in geometric_candidates),
            "best_exact_demonstrations": (
                geometric_candidates[0]["exact_demonstrations"] if geometric_candidates else 0),
            "best_mean_accuracy": (
                geometric_candidates[0]["mean_cell_accuracy"] if geometric_candidates else 0.0),
        }

        candidates = []
        for candidate in sequence_candidates:
            item = dict(candidate)
            item["rule_type"] = "object_sequence"
            item["complexity"] = len(item["sequence"])
            candidates.append(item)
        for candidate in expansion_candidates:
            candidates.append(dict(candidate))
        for candidate in geometric_candidates:
            item = dict(candidate)
            item["rule_type"] = "geometric_transform"
            item["mean_accuracy"] = item["mean_cell_accuracy"]
            candidates.append(item)

        if not candidates:
            raise RuntimeError("Discovery returned no candidate hypotheses")
        candidates.sort(key=_candidate_sort_key)
        training_audit = candidates[0]
        candidate_accepted = bool(training_audit["all_exact"])
        target = validate_grid(held_out["output"])

        if candidate_accepted:
            if training_audit["rule_type"] == "grid_expansion":
                selected_rule = {
                    "type": "grid_expansion",
                    "rule": dict(training_audit["rule"]),
                }
                chosen_sequence = None
                prediction = validate_grid(apply_expansion_rule(
                    held_out["input"], training_audit["rule"]))
            elif training_audit["rule_type"] == "geometric_transform":
                operations = list(training_audit["operations"])
                selected_rule = {
                    "type": "geometric_transform",
                    "operations": operations,
                }
                chosen_sequence = None
                prediction = validate_grid(Hypothesis(tuple(operations)).apply(
                    held_out["input"]))
            else:
                chosen_sequence = training_audit["sequence"]
                selected_rule = {
                    "type": "object_sequence",
                    "sequence": [dict(step) for step in chosen_sequence],
                }
                prediction = validate_grid(apply_sequence(
                    held_out["input"], chosen_sequence, background, connectivity))

            dimension_mismatch = (
                len(prediction) != len(target) or len(prediction[0]) != len(target[0]))
            if dimension_mismatch:
                held_out_exact = False
                held_out_accuracy = 0.0
                held_out_mismatch_count = len(target) * len(target[0])
            else:
                metrics = evaluate(prediction, target)
                held_out_exact = metrics.exact
                held_out_accuracy = metrics.accuracy
                held_out_mismatch_count = metrics.mismatch_count
            rejection_reason = None
        else:
            chosen_sequence = None
            selected_rule = None
            prediction = None
            dimension_mismatch = False
            held_out_exact = False
            held_out_accuracy = 0.0
            held_out_mismatch_count = len(target) * len(target[0])
            rejection_reason = "no_returned_candidate_exactly_fits_all_training_demonstrations"

        combined_diagnostics = dict(sequence_diagnostics)
        combined_diagnostics["sequence_search"] = dict(sequence_diagnostics)
        combined_diagnostics["grid_expansion_search"] = expansion_diagnostics
        combined_diagnostics["grid_expansion_candidate_count"] = len(expansion_candidates)
        combined_diagnostics["geometric_transform_search"] = geometric_diagnostics
        combined_diagnostics["selected_candidate_type"] = (
            training_audit["rule_type"] if candidate_accepted else None)
        combined_diagnostics["selected_candidate_exact_demonstrations"] = (
            training_audit["exact_demonstrations"])
        combined_diagnostics["selected_candidate_mean_accuracy"] = (
            training_audit["mean_accuracy"])
        combined_diagnostics["selected_candidate_dimension_mismatch_count"] = (
            training_audit.get("dimension_mismatch_demonstrations", 0))

        folds.append({
            "held_out_demonstration": held_out_index,
            "training_demonstration_count": len(training),
            "selected_sequence": None if chosen_sequence is None else [
                dict(step) for step in chosen_sequence],
            "selected_rule": selected_rule,
            "candidate_accepted": candidate_accepted,
            "candidate_rejection_reason": rejection_reason,
            "training_exact_demonstrations": training_audit["exact_demonstrations"],
            "training_all_exact": training_audit["all_exact"],
            "training_mean_accuracy": training_audit["mean_accuracy"],
            "search_diagnostics": combined_diagnostics,
            "held_out_exact": held_out_exact,
            "held_out_accuracy": held_out_accuracy,
            "held_out_mismatch_count": held_out_mismatch_count,
            "held_out_dimension_mismatch": dimension_mismatch,
            "prediction": prediction,
        })

    return {
        "fold_count": len(folds),
        "beam_width": beam_width,
        "held_out_exact_count": sum(fold["held_out_exact"] for fold in folds),
        "held_out_exact_rate": sum(fold["held_out_exact"] for fold in folds) / len(folds),
        "held_out_mean_accuracy": sum(fold["held_out_accuracy"] for fold in folds) / len(folds),
        "training_all_exact_fold_count": sum(fold["training_all_exact"] for fold in folds),
        "candidate_accepted_fold_count": sum(fold["candidate_accepted"] for fold in folds),
        "candidate_abstained_fold_count": sum(not fold["candidate_accepted"] for fold in folds),
        "candidate_acceptance_rate": sum(fold["candidate_accepted"] for fold in folds) / len(folds),
        "folds": folds,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "nested_discovery_leave_one_out",
        "split": "demonstration_folds",
        "search_scope": "bounded_object_sequence_grid_expansion_and_geometric_transform_families",
    }

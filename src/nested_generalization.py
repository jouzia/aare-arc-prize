"""Fold-wise rule discovery and withheld demonstration validation.

Discovery is rerun using only each fold's training demonstrations. The selected
rule is then evaluated on that fold's withheld demonstration.
"""
from .sequence_rules import search_sequences, apply_sequence
from .evaluator import evaluate, validate_grid


def discover_and_validate(demonstrations, beam_width=1, background=0, connectivity=4):
    """Run bounded discovery per fold, then test only the top training candidate.

    Candidate selection uses training-fold demonstrations exclusively. The
    withheld output is used solely for the final fold metrics.
    """
    if not isinstance(demonstrations, list) or len(demonstrations) < 2:
        raise ValueError("At least two demonstrations are required")
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or beam_width < 1:
        raise ValueError("beam_width must be a positive integer")
    folds = []
    for held_out_index, held_out in enumerate(demonstrations):
        training = [pair for i, pair in enumerate(demonstrations) if i != held_out_index]
        candidates = search_sequences(training, beam_width=beam_width,
                                     background=background, connectivity=connectivity)
        if not candidates:
            raise RuntimeError("Discovery returned no candidate sequences")
        chosen = candidates[0]["sequence"]
        training_audit = candidates[0]
        prediction = validate_grid(apply_sequence(held_out["input"], chosen, background, connectivity))
        target = validate_grid(held_out["output"])
        dimension_mismatch = (len(prediction) != len(target) or len(prediction[0]) != len(target[0]))
        if dimension_mismatch:
            # Different output dimensions invalidate the prediction, but must
            # not abort the remaining folds or the dataset-level evaluation.
            held_out_exact = False
            held_out_accuracy = 0.0
            held_out_mismatch_count = len(target) * len(target[0])
        else:
            metrics = evaluate(prediction, target)
            held_out_exact = metrics.exact
            held_out_accuracy = metrics.accuracy
            held_out_mismatch_count = metrics.mismatch_count
        folds.append({
            "held_out_demonstration": held_out_index,
            "training_demonstration_count": len(training),
            "selected_sequence": [dict(step) for step in chosen],
            "training_exact_demonstrations": training_audit["exact_demonstrations"],
            "training_all_exact": training_audit["all_exact"],
            "training_mean_accuracy": training_audit["mean_accuracy"],
            "held_out_exact": held_out_exact,
            "held_out_accuracy": held_out_accuracy,
            "held_out_mismatch_count": held_out_mismatch_count,
            "held_out_dimension_mismatch": dimension_mismatch,
            "prediction": prediction,
        })
    return {
        "fold_count": len(folds),
        "held_out_exact_count": sum(f["held_out_exact"] for f in folds),
        "held_out_exact_rate": sum(f["held_out_exact"] for f in folds)/len(folds),
        "held_out_mean_accuracy": sum(f["held_out_accuracy"] for f in folds)/len(folds),
        "training_all_exact_fold_count": sum(f["training_all_exact"] for f in folds),
        "folds": folds,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "nested_discovery_leave_one_out",
        "split": "demonstration_folds",
        "search_scope": "bounded_two_step_rule_family",
    }

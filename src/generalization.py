"""Controlled leave-one-demonstration-out assessment for fixed rule hypotheses.

This module evaluates a supplied hypothesis across demonstration folds. It does
not discover rules using held-out outputs and does not imply ARC test performance.
"""
from .sequence_rules import apply_sequence
from .evaluator import evaluate


def leave_one_out_sequence(sequence, demonstrations, background=0, connectivity=4):
    """Assess a fixed sequence on each withheld demonstration.

    Each fold reports training fit separately from withheld performance. The
    candidate sequence is supplied externally and is never modified by this
    function, so callers must not use the held-out output to construct it.
    """
    if not sequence:
        raise ValueError("Sequence must be nonempty")
    if not isinstance(demonstrations, list) or len(demonstrations) < 2:
        raise ValueError("At least two demonstrations are required")
    folds = []
    for held_out_index, held_out in enumerate(demonstrations):
        training = [pair for i, pair in enumerate(demonstrations)
                    if i != held_out_index]
        training_results = []
        for i, pair in enumerate(training):
            prediction = apply_sequence(pair["input"], sequence, background, connectivity)
            metrics = evaluate(prediction, pair["output"])
            training_results.append({"exact": metrics.exact,
                                    "accuracy": metrics.accuracy,
                                    "mismatch_count": metrics.mismatch_count})
        held_prediction = apply_sequence(held_out["input"], sequence, background, connectivity)
        held_metrics = evaluate(held_prediction, held_out["output"])
        folds.append({
            "held_out_demonstration": held_out_index,
            "training_demonstration_count": len(training),
            "training_exact": all(x["exact"] for x in training_results),
            "training_mean_accuracy": sum(x["accuracy"] for x in training_results)/len(training_results),
            "held_out_exact": held_metrics.exact,
            "held_out_accuracy": held_metrics.accuracy,
            "held_out_mismatch_count": held_metrics.mismatch_count,
            "prediction": held_prediction,
        })
    return {
        "sequence": [dict(step) for step in sequence],
        "fold_count": len(folds),
        "held_out_exact_count": sum(f["held_out_exact"] for f in folds),
        "held_out_exact_rate": sum(f["held_out_exact"] for f in folds)/len(folds),
        "held_out_mean_accuracy": sum(f["held_out_accuracy"] for f in folds)/len(folds),
        "training_consistent_fold_count": sum(f["training_exact"] for f in folds),
        "folds": folds,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "leave_one_demonstration_out",
        "split": "demonstration_folds",
    }

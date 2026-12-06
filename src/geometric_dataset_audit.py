"""Training-only, fold-wise audit of the bounded geometric hypothesis family.

For every task, each demonstration is withheld in turn. Geometric hypotheses
are discovered only from the remaining training demonstrations, and a
hypothesis is applied to the withheld input only when it exactly fits every
discovery demonstration. ARC test records are never accessed.
"""
from pathlib import Path

from .dataset_evaluation import _load_training_tasks
from .evaluator import evaluate, validate_grid
from .hypothesis import Hypothesis, search_hypotheses
from .task_io import validate_pair


def audit_geometric_training_dataset(dataset_source):
    """Run geometric-only nested leave-one-out diagnostics over ARC train data."""
    source = Path(dataset_source)
    if not source.exists() or not (source.is_dir() or source.is_file()):
        raise ValueError("Dataset source does not exist or is not a file/directory")

    task_reports = []
    skipped = []
    fold_reports = []

    for task_id, demonstrations in _load_training_tasks(source):
        for pair in demonstrations:
            validate_pair(pair, require_output=True)
        if len(demonstrations) < 2:
            skipped.append({
                "task_id": task_id,
                "reason": "fewer_than_two_training_demonstrations",
            })
            continue

        folds = []
        for held_out_index, held_out in enumerate(demonstrations):
            discovery = [
                pair for index, pair in enumerate(demonstrations)
                if index != held_out_index
            ]
            candidates = search_hypotheses(discovery, max_depth=2)
            exact_candidates = [candidate for candidate in candidates if candidate["all_exact"]]

            if exact_candidates:
                selected = exact_candidates[0]
                operations = tuple(selected["operations"])
                prediction = validate_grid(Hypothesis(operations).apply(held_out["input"]))
                target = validate_grid(held_out["output"])
                dimension_mismatch = (
                    len(prediction) != len(target)
                    or len(prediction[0]) != len(target[0])
                )
                if dimension_mismatch:
                    held_out_exact = False
                    held_out_accuracy = 0.0
                    mismatch_count = len(target) * len(target[0])
                else:
                    metrics = evaluate(prediction, target)
                    held_out_exact = metrics.exact
                    held_out_accuracy = metrics.accuracy
                    mismatch_count = metrics.mismatch_count
                selected_hypothesis = selected["hypothesis"]
            else:
                selected_hypothesis = None
                prediction = None
                dimension_mismatch = False
                held_out_exact = False
                held_out_accuracy = 0.0
                mismatch_count = len(held_out["output"]) * len(held_out["output"][0])

            fold = {
                "held_out_demonstration": held_out_index,
                "discovery_demonstration_count": len(discovery),
                "geometric_candidate_count": len(candidates),
                "geometric_exact_fit_count": len(exact_candidates),
                "selected_hypothesis": selected_hypothesis,
                "candidate_accepted": bool(exact_candidates),
                "held_out_exact": held_out_exact,
                "held_out_accuracy": held_out_accuracy,
                "held_out_mismatch_count": mismatch_count,
                "held_out_dimension_mismatch": dimension_mismatch,
                "prediction": prediction,
            }
            folds.append(fold)
            fold_reports.append(fold)

        task_reports.append({
            "task_id": task_id,
            "training_demonstration_count": len(demonstrations),
            "fold_count": len(folds),
            "geometric_candidate_accepted_fold_count": sum(
                fold["candidate_accepted"] for fold in folds
            ),
            "geometric_held_out_exact_count": sum(
                fold["held_out_exact"] for fold in folds
            ),
            "geometric_held_out_exact_rate": (
                sum(fold["held_out_exact"] for fold in folds) / len(folds)
            ),
            "folds": folds,
        })

    if not task_reports and not skipped:
        raise ValueError("No task records found")

    total_folds = len(fold_reports)
    accepted_folds = sum(fold["candidate_accepted"] for fold in fold_reports)
    exact_folds = sum(fold["held_out_exact"] for fold in fold_reports)
    return {
        "dataset_source": str(source),
        "tasks_evaluated": len(task_reports),
        "tasks_skipped": skipped,
        "fold_count": total_folds,
        "geometric_candidate_accepted_fold_count": accepted_folds,
        "geometric_candidate_acceptance_rate": (
            accepted_folds / total_folds if total_folds else None
        ),
        "geometric_held_out_exact_count": exact_folds,
        "geometric_held_out_exact_rate": (
            exact_folds / total_folds if total_folds else None
        ),
        "task_results": task_reports,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "geometric_only_nested_discovery_leave_one_out",
        "data_scope": "training_demonstrations_only",
        "test_targets_accessed": False,
        "test_inputs_accessed": False,
        "search_scope": "identity_reflections_rotations_and_compositions_up_to_depth_two",
    }

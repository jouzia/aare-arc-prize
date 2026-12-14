"""Ambiguity-aware nested validation using exact-fit candidate consensus.

This evaluator is deliberately separate from nested_generalization.py so the
original best-candidate evaluator and its recorded results remain unchanged.
Candidates are discovered from each fold's discovery demonstrations only.
They are applied to the held-out input; a prediction is emitted only when all
exact-fit candidates produce the same grid. The held-out output is read only
after that decision, for scoring.
"""
import hashlib
import json
from pathlib import Path

from .dataset_evaluation import _load_training_tasks, write_report
from .evaluator import evaluate, validate_grid
from .grid_expansion_rules import apply_expansion_rule, search_expansion_rules
from .hypothesis import Hypothesis, search_hypotheses
from .sequence_rules import apply_sequence, search_sequences_with_diagnostics


def _fingerprint(grid):
    canonical = json.dumps(grid, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _discover_exact_candidates(demonstrations, beam_width, background, connectivity):
    sequence_candidates, sequence_diagnostics = search_sequences_with_diagnostics(
        demonstrations, beam_width=beam_width,
        background=background, connectivity=connectivity, return_all_exact=True)
    expansion_candidates, expansion_diagnostics = search_expansion_rules(demonstrations)
    geometric_candidates = search_hypotheses(demonstrations, max_depth=2)

    candidates = []
    for item in sequence_candidates:
        if item["all_exact"]:
            candidates.append({
                "family": "object_sequence",
                "description": {"sequence": [dict(step) for step in item["sequence"]]},
                "apply": lambda grid, sequence=item["sequence"]: apply_sequence(
                    grid, sequence, background, connectivity),
            })
    for item in expansion_candidates:
        if item["all_exact"]:
            rule = dict(item["rule"])
            candidates.append({
                "family": "grid_expansion",
                "description": {"rule": rule},
                "apply": lambda grid, rule=rule: apply_expansion_rule(grid, rule),
            })
    for item in geometric_candidates:
        if item["all_exact"]:
            operations = tuple(item["operations"])
            candidates.append({
                "family": "geometric_transform",
                "description": {"operations": list(operations)},
                "apply": lambda grid, operations=operations: Hypothesis(operations).apply(grid),
            })

    diagnostics = {
        "object_sequence_search": sequence_diagnostics,
        "grid_expansion_search": expansion_diagnostics,
        "geometric_transform_candidate_count": len(geometric_candidates),
        "geometric_transform_exact_fit_count": sum(
            item["all_exact"] for item in geometric_candidates),
        "returned_object_sequence_candidate_count": len(sequence_candidates),
        "object_sequence_exact_fit_count": sum(
            item["all_exact"] for item in sequence_candidates),
        "grid_expansion_candidate_count": len(expansion_candidates),
        "grid_expansion_exact_fit_count": sum(
            item["all_exact"] for item in expansion_candidates),
    }
    return candidates, diagnostics


def discover_and_validate_consensus(
        demonstrations, beam_width=12, background=0, connectivity=4):
    """Validate folds by requiring exact-fit candidates to agree on held-out input."""
    if not isinstance(demonstrations, list) or len(demonstrations) < 2:
        raise ValueError("At least two demonstrations are required")
    if isinstance(beam_width, bool) or not isinstance(beam_width, int) or beam_width < 1:
        raise ValueError("beam_width must be a positive integer")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    folds = []
    for held_out_index, held_out in enumerate(demonstrations):
        discovery = [
            pair for index, pair in enumerate(demonstrations)
            if index != held_out_index
        ]
        candidates, diagnostics = _discover_exact_candidates(
            discovery, beam_width, background, connectivity)

        # The held-out input is used only to compare candidate predictions.
        # The held-out output is intentionally not read until after the decision.
        held_out_input = validate_grid(held_out["input"])
        prediction_records = []
        application_errors = []
        for candidate_index, candidate in enumerate(candidates):
            try:
                prediction = validate_grid(candidate["apply"](held_out_input))
                canonical_grid = json.dumps(
                    prediction, separators=(",", ":"), ensure_ascii=True)
                prediction_records.append({
                    "candidate_index": candidate_index,
                    "family": candidate["family"],
                    "canonical_grid": canonical_grid,
                    "fingerprint": _fingerprint(prediction),
                    "prediction": prediction,
                })
            except Exception as error:
                application_errors.append({
                    "candidate_index": candidate_index,
                    "family": candidate["family"],
                    "error_type": type(error).__name__,
                })

        unique_predictions = {
            item["canonical_grid"] for item in prediction_records
        }
        prediction_consensus = (
            len(candidates) > 0
            and not application_errors
            and len(unique_predictions) == 1
        )

        if prediction_consensus:
            prediction = prediction_records[0]["prediction"]
            accepted = True
            rejection_reason = None
            decision = "emit_consensus_prediction"
        else:
            prediction = None
            accepted = False
            if not candidates:
                rejection_reason = "no_returned_candidate_exactly_fits_all_discovery_demonstrations"
            elif application_errors:
                rejection_reason = "one_or_more_exact_fit_candidates_failed_on_held_out_input"
            else:
                rejection_reason = "exact_fit_candidates_disagree_on_held_out_input"
            decision = "abstain"

        # Only now inspect the held-out output, strictly for evaluation.
        target = validate_grid(held_out["output"])
        dimension_mismatch = False
        prediction_scored = accepted
        if accepted:
            dimension_mismatch = (
                len(prediction) != len(target)
                or len(prediction[0]) != len(target[0])
            )
            if dimension_mismatch:
                held_out_exact = False
                held_out_accuracy = 0.0
                held_out_mismatch_count = len(target) * len(target[0])
            else:
                metrics = evaluate(prediction, target)
                held_out_exact = metrics.exact
                held_out_accuracy = metrics.accuracy
                held_out_mismatch_count = metrics.mismatch_count
        else:
            held_out_exact = False
            held_out_accuracy = None
            held_out_mismatch_count = None

        folds.append({
            "held_out_demonstration": held_out_index,
            "discovery_demonstration_count": len(discovery),
            "candidate_accepted": accepted,
            "decision": decision,
            "candidate_rejection_reason": rejection_reason,
            "exact_fit_candidate_count": len(candidates),
            "exact_fit_candidate_counts_by_family": {
                family: sum(item["family"] == family for item in candidates)
                for family in (
                    "object_sequence", "grid_expansion", "geometric_transform"
                )
            },
            "unique_held_out_prediction_count": len(unique_predictions),
            "candidate_prediction_fingerprints": [
                {
                    "candidate_index": item["candidate_index"],
                    "family": item["family"],
                    "sha256": item["fingerprint"],
                }
                for item in prediction_records
            ],
            "candidate_application_errors": application_errors,
            "exact_fit_candidates": [
                {
                    "family": item["family"],
                    **item["description"],
                }
                for item in candidates
            ],
            "search_diagnostics": diagnostics,
            "prediction": prediction,
            "prediction_scored": prediction_scored,
            "held_out_exact": held_out_exact,
            "held_out_accuracy": held_out_accuracy,
            "held_out_mismatch_count": held_out_mismatch_count,
            "held_out_dimension_mismatch": dimension_mismatch,
        })

    fold_count = len(folds)
    accepted_count = sum(item["candidate_accepted"] for item in folds)
    exact_count = sum(item["held_out_exact"] for item in folds)
    return {
        "fold_count": fold_count,
        "beam_width": beam_width,
        "held_out_exact_count": exact_count,
        "held_out_exact_rate": exact_count / fold_count,
        "held_out_mean_accuracy": (
            sum(item["held_out_accuracy"] for item in folds if item["prediction_scored"])
            / sum(item["prediction_scored"] for item in folds)
            if any(item["prediction_scored"] for item in folds) else None
        ),
        "prediction_scored_fold_count": sum(
            item["prediction_scored"] for item in folds),
        "candidate_accepted_fold_count": accepted_count,
        "candidate_abstained_fold_count": fold_count - accepted_count,
        "candidate_acceptance_rate": accepted_count / fold_count,
        "conditional_exactness": exact_count / accepted_count if accepted_count else None,
        "folds": folds,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "ambiguity_aware_nested_discovery_leave_one_out",
        "split": "demonstration_folds",
        "data_scope": "ARC_training_demonstrations_only",
        "test_inputs_accessed": False,
        "test_targets_accessed": False,
        "candidate_selection_uses_held_out_target": False,
        "held_out_input_used_for_candidate_prediction_comparison": True,
        "consensus_policy": "emit_only_if_all_returned_exact_fit_candidates_predict_identical_grids",
        "candidate_search_scope": (
            "bounded_object_sequence_grid_expansion_and_geometric_transform_families"
        ),
        "candidate_pool_limitation": (
            "Object-sequence candidates include every exact fit within the "
            "bounded two-step composition pool after first-stage beam pruning; "
            "this is not an exhaustive search of the full rule space."
        ),
    }


def evaluate_training_directory_consensus(
        task_source, limit_tasks=None, beam_width=12, background=0,
        connectivity=4, progress_callback=None):
    """Run ambiguity-aware nested validation on ARC train demonstrations only."""
    root = Path(task_source)
    if not root.exists() or not (root.is_dir() or root.is_file()):
        raise ValueError("Dataset source does not exist or is not a file/directory")
    if limit_tasks is not None and (
            isinstance(limit_tasks, bool) or not isinstance(limit_tasks, int)
            or limit_tasks < 1):
        raise ValueError("limit_tasks must be a positive integer or None")

    task_reports = []
    skipped = []
    files_considered = 0
    completed = 0
    for task_id, train in _load_training_tasks(root):
        if limit_tasks is not None and files_considered >= limit_tasks:
            break
        files_considered += 1
        for pair in train:
            if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
                raise ValueError("Each training pair must contain input and output")
            validate_grid(pair["input"])
        if len(train) < 2:
            skipped.append({
                "task_id": task_id,
                "reason": "fewer_than_two_training_demonstrations",
            })
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, task_id, 0)
            continue

        report = discover_and_validate_consensus(
            train, beam_width=beam_width, background=background,
            connectivity=connectivity)
        task_reports.append({
            "task_id": task_id,
            "training_demonstration_count": len(train),
            "validation": report,
        })
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, task_id, report["fold_count"])

    if files_considered == 0:
        raise ValueError("No task records found")

    folds = [
        fold for task in task_reports
        for fold in task["validation"]["folds"]
    ]
    fold_count = len(folds)
    accepted_count = sum(item["candidate_accepted"] for item in folds)
    exact_count = sum(item["held_out_exact"] for item in folds)
    return {
        "dataset_source": str(root),
        "files_considered": files_considered,
        "tasks_evaluated": len(task_reports),
        "tasks_skipped": skipped,
        "fold_count": fold_count,
        "beam_width": beam_width,
        "held_out_exact_count": exact_count,
        "held_out_exact_rate": exact_count / fold_count if fold_count else None,
        "held_out_mean_accuracy": (
            sum(item["held_out_accuracy"] for item in folds if item["prediction_scored"])
            / sum(item["prediction_scored"] for item in folds)
            if any(item["prediction_scored"] for item in folds) else None
        ),
        "prediction_scored_fold_count": sum(
            item["prediction_scored"] for item in folds),
        "candidate_accepted_fold_count": accepted_count,
        "candidate_abstained_fold_count": fold_count - accepted_count,
        "candidate_acceptance_rate": (
            accepted_count / fold_count if fold_count else None
        ),
        "conditional_exactness": exact_count / accepted_count if accepted_count else None,
        "task_results": task_reports,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "ambiguity_aware_nested_discovery_leave_one_out",
        "data_scope": "ARC_training_demonstrations_only",
        "test_inputs_accessed": False,
        "test_targets_accessed": False,
        "candidate_selection_uses_held_out_target": False,
        "held_out_input_used_for_candidate_prediction_comparison": True,
        "consensus_policy": "emit_only_if_all_returned_exact_fit_candidates_predict_identical_grids",
        "candidate_pool_limitation": (
            "Object-sequence candidates are limited to the returned beam; "
            "this is not an exhaustive search of the full rule space."
        ),
    }


def write_consensus_report(report, output_path):
    """Use the existing JSON report writer for a separate consensus artifact."""
    return write_report(report, output_path)

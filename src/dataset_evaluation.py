"""Reproducible dataset-level evaluation using ARC training demonstrations only."""
import json
from pathlib import Path
from .task_io import load_task_json, task_pairs
from .nested_generalization import discover_and_validate


def evaluate_training_directory(task_directory, limit_tasks=None, beam_width=1,
                                background=0, connectivity=4):
    """Evaluate sorted task JSON files using only each task's train pairs.

    The task's test inputs and any accompanying test outputs are intentionally
    not read by this evaluator. A directory should contain training task JSONs.
    """
    root = Path(task_directory)
    if not root.is_dir():
        raise ValueError("Task directory does not exist or is not a directory")
    if limit_tasks is not None and (isinstance(limit_tasks, bool) or
                                    not isinstance(limit_tasks, int) or limit_tasks < 1):
        raise ValueError("limit_tasks must be a positive integer or None")
    paths = sorted(root.glob("*.json"))
    if limit_tasks is not None:
        paths = paths[:limit_tasks]
    if not paths:
        raise ValueError("No task JSON files found")
    task_reports = []
    skipped = []
    for path in paths:
        task = load_task_json(path)
        train, _ = task_pairs(task)
        if len(train) < 2:
            skipped.append({"task_id": path.stem, "reason": "fewer_than_two_training_demonstrations"})
            continue
        report = discover_and_validate(train, beam_width=beam_width,
                                       background=background, connectivity=connectivity)
        task_reports.append({
            "task_id": path.stem,
            "training_demonstration_count": len(train),
            "validation": report,
        })
    fold_results = [fold for task in task_reports
                    for fold in task["validation"]["folds"]]
    return {
        "dataset_directory": str(root),
        "files_considered": len(paths),
        "tasks_evaluated": len(task_reports),
        "tasks_skipped": skipped,
        "fold_count": len(fold_results),
        "held_out_exact_count": sum(f["held_out_exact"] for f in fold_results),
        "held_out_exact_rate": (sum(f["held_out_exact"] for f in fold_results) /
                                len(fold_results)) if fold_results else None,
        "held_out_mean_accuracy": (sum(f["held_out_accuracy"] for f in fold_results) /
                                   len(fold_results)) if fold_results else None,
        "task_results": task_reports,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "nested_discovery_leave_one_out",
        "data_scope": "training_demonstrations_only",
        "test_targets_accessed": False,
        "search_scope": "bounded_two_step_rule_family",
    }


def write_report(report, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path

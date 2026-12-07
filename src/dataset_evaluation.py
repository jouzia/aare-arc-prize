"""Reproducible dataset-level evaluation using ARC training demonstrations only."""
import json
from pathlib import Path

from .task_io import validate_pair
from .nested_generalization import discover_and_validate


def _load_training_tasks(source):
    """Yield (task_id, train_pairs) from task files or an ARC task dictionary.

    Supports a directory of task JSONs, an official {task_id: task} ARC JSON
    file, or a single task JSON. Only the train member is accessed.
    """
    path = Path(source)
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if not files:
            raise ValueError("No task JSON files found")
        for task_file in files:
            with task_file.open("r", encoding="utf-8-sig") as handle:
                task = json.load(handle)
            if not isinstance(task, dict) or not isinstance(task.get("train"), list):
                raise ValueError(f"{task_file.name}: expected a task object with a train array")
            yield task_file.stem, task["train"]
        return

    if not path.is_file():
        raise ValueError("Dataset source does not exist or is not a file/directory")
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Dataset JSON must be a nonempty object")

    if "train" in payload:
        if not isinstance(payload["train"], list):
            raise ValueError("Task train field must be an array")
        yield path.stem, payload["train"]
        return

    for task_id in sorted(payload):
        task = payload[task_id]
        if not isinstance(task, dict) or not isinstance(task.get("train"), list):
            raise ValueError(f"{task_id}: expected a task object with a train array")
        yield str(task_id), task["train"]


def evaluate_training_directory(task_directory, limit_tasks=None, beam_width=1,
                                background=0, connectivity=4, progress_callback=None):
    """Evaluate training demonstrations from a directory or ARC JSON file.

    Only train pairs are validated and passed to nested discovery. Test inputs
    and outputs are not accessed by the evaluator.

    If supplied, progress_callback receives (completed_tasks, task_id, fold_count)
    after each task has been fully evaluated or skipped.
    """
    root = Path(task_directory)
    if not root.exists() or not (root.is_dir() or root.is_file()):
        raise ValueError("Dataset source does not exist or is not a file/directory")
    if limit_tasks is not None and (
            isinstance(limit_tasks, bool) or not isinstance(limit_tasks, int) or limit_tasks < 1):
        raise ValueError("limit_tasks must be a positive integer or None")

    task_reports = []
    skipped = []
    files_considered = 0
    completed_tasks = 0
    for task_id, train in _load_training_tasks(root):
        if limit_tasks is not None and files_considered >= limit_tasks:
            break
        files_considered += 1
        for pair in train:
            validate_pair(pair, require_output=True)
        if len(train) < 2:
            skipped.append({
                "task_id": task_id,
                "reason": "fewer_than_two_training_demonstrations"})
            completed_tasks += 1
            if progress_callback is not None:
                progress_callback(completed_tasks, task_id, 0)
            continue
        report = discover_and_validate(
            train, beam_width=beam_width, background=background, connectivity=connectivity)
        task_reports.append({
            "task_id": task_id,
            "training_demonstration_count": len(train),
            "validation": report,
        })
        completed_tasks += 1
        if progress_callback is not None:
            progress_callback(completed_tasks, task_id, report["fold_count"])

    if files_considered == 0:
        raise ValueError("No task records found")
    fold_results = [
        fold for task in task_reports for fold in task["validation"]["folds"]]
    return {
        "dataset_source": str(root),
        "files_considered": files_considered,
        "tasks_evaluated": len(task_reports),
        "tasks_skipped": skipped,
        "fold_count": len(fold_results),
        "beam_width": beam_width,
        "held_out_exact_count": sum(fold["held_out_exact"] for fold in fold_results),
        "held_out_exact_rate": (
            sum(fold["held_out_exact"] for fold in fold_results) / len(fold_results)
            if fold_results else None),
        "held_out_mean_accuracy": (
            sum(fold["held_out_accuracy"] for fold in fold_results) / len(fold_results)
            if fold_results else None),
        "candidate_accepted_fold_count": sum(
            fold["candidate_accepted"] for fold in fold_results),
        "candidate_abstained_fold_count": sum(
            not fold["candidate_accepted"] for fold in fold_results),
        "candidate_acceptance_rate": (
            sum(fold["candidate_accepted"] for fold in fold_results) / len(fold_results)
            if fold_results else None),
        "task_results": task_reports,
        "evidence_status": "hypothesis_validation",
        "validation_protocol": "nested_discovery_leave_one_out",
        "data_scope": "training_demonstrations_only",
        "test_targets_accessed": False,
        "test_inputs_accessed": False,
        "search_scope": "bounded_object_sequence_grid_expansion_and_geometric_transform_families",
    }


def write_report(report, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path

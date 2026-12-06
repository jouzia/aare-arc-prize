"""CLI for geometric-only nested audit over ARC training demonstrations."""
import argparse
import json
from pathlib import Path

from .geometric_dataset_audit import audit_geometric_training_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Audit bounded geometric hypotheses using ARC train demonstrations only."
    )
    parser.add_argument(
        "dataset_source",
        help="Directory of task JSONs, official ARC task-dictionary JSON, or one task JSON",
    )
    parser.add_argument(
        "--output", default="aare-geometric-training-audit.json",
        help="Path for the JSON audit report",
    )
    parser.add_argument(
        "--progress-every", type=int, default=10,
        help="Print a progress line after this many tasks (default: 10)",
    )
    args = parser.parse_args()
    if args.progress_every < 1:
        parser.error("--progress-every must be at least 1")

    def report_progress(completed_tasks, task_id, fold_count):
        if completed_tasks % args.progress_every == 0:
            print(
                f"Progress: {completed_tasks} tasks processed; "
                f"latest={task_id}; folds_in_task={fold_count}",
                flush=True,
            )

    print("Starting geometric training-only audit...", flush=True)
    report = audit_geometric_training_dataset(
        args.dataset_source, progress_callback=report_progress
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "Completed: "
        f"{report['tasks_evaluated']} tasks evaluated, "
        f"{len(report['tasks_skipped'])} skipped, "
        f"{report['fold_count']} folds, "
        f"{report['geometric_candidate_accepted_fold_count']} accepted, "
        f"{report['geometric_held_out_exact_count']} held-out exact. "
        f"Report: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()

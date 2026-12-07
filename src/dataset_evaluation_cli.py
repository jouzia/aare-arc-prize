"""Run nested AARE evaluation on ARC training demonstrations."""
import argparse

from .dataset_evaluation import evaluate_training_directory, write_report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate bounded AARE discovery using ARC training demonstrations only.")
    parser.add_argument(
        "dataset_source",
        help="Directory of task JSONs, official ARC task-dictionary JSON, or one task JSON")
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--background", type=int, default=0)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=4)
    parser.add_argument("--output", default="aare-dataset-evaluation.json")
    parser.add_argument(
        "--progress-every", type=int, default=10,
        help="Print a progress line after this many tasks (default: 10)")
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

    print("Starting combined training-only evaluation...", flush=True)
    report = evaluate_training_directory(
        args.dataset_source, limit_tasks=args.limit_tasks,
        beam_width=args.beam_width, background=args.background,
        connectivity=args.connectivity, progress_callback=report_progress)
    output = write_report(report, args.output)
    print(
        "Completed: "
        f"{report['tasks_evaluated']} tasks evaluated, "
        f"{len(report['tasks_skipped'])} skipped, "
        f"{report['fold_count']} folds, "
        f"{report['candidate_accepted_fold_count']} accepted, "
        f"{report['held_out_exact_count']} held-out exact. "
        f"Report: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()

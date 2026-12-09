"""Run ambiguity-aware consensus evaluation on ARC training demonstrations."""
import argparse

from .ambiguity_aware_evaluation import (
    evaluate_training_directory_consensus,
    write_consensus_report,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate ambiguity-aware candidate consensus using ARC training "
            "demonstrations only."
        )
    )
    parser.add_argument("dataset_source")
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--background", type=int, default=0)
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--output", default="aare-ambiguity-consensus-evaluation.json"
    )
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()
    if args.progress_every < 1:
        parser.error("--progress-every must be at least 1")

    def progress(completed, task_id, folds):
        if completed % args.progress_every == 0:
            print(
                f"Progress: {completed} tasks processed; "
                f"latest={task_id}; folds_in_task={folds}",
                flush=True,
            )

    print("Starting ambiguity-aware consensus evaluation...", flush=True)
    report = evaluate_training_directory_consensus(
        args.dataset_source,
        limit_tasks=args.limit_tasks,
        beam_width=args.beam_width,
        background=args.background,
        connectivity=args.connectivity,
        progress_callback=progress,
    )
    output = write_consensus_report(report, args.output)
    print(
        "Completed: "
        f"{report['tasks_evaluated']} tasks evaluated, "
        f"{len(report['tasks_skipped'])} skipped, "
        f"{report['fold_count']} folds, "
        f"{report['candidate_accepted_fold_count']} consensus predictions, "
        f"{report['candidate_abstained_fold_count']} abstentions, "
        f"{report['held_out_exact_count']} held-out exact. "
        f"Report: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()

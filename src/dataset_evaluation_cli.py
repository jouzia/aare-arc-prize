"""Run nested AARE evaluation on ARC training demonstrations."""
import argparse
import json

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
    args = parser.parse_args()
    report = evaluate_training_directory(
        args.dataset_source, limit_tasks=args.limit_tasks,
        beam_width=args.beam_width, background=args.background,
        connectivity=args.connectivity)
    write_report(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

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
    args = parser.parse_args()
    report = audit_geometric_training_dataset(args.dataset_source)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

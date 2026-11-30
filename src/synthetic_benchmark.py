"""Small deterministic synthetic benchmark for fixed object-rule hypotheses.

Cases are intentionally toy and transparent. They validate instrumentation,
not ARC-wide capability.
"""
from .sequence_rules import apply_sequence
from .evaluator import evaluate


def run_synthetic_benchmark(cases, background=0, connectivity=4):
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark cases must be a nonempty list")
    reports = []
    for case_index, case in enumerate(cases):
        if not case.get("name") or not case.get("sequence") or not case.get("examples"):
            raise ValueError("Each case needs a name, sequence, and examples")
        example_reports = []
        for example_index, example in enumerate(case["examples"]):
            prediction = apply_sequence(example["input"], case["sequence"],
                                       background, connectivity)
            metrics = evaluate(prediction, example["output"])
            example_reports.append({
                "example": example_index,
                "exact": metrics.exact,
                "accuracy": metrics.accuracy,
                "mismatch_count": metrics.mismatch_count,
                "prediction": prediction,
            })
        reports.append({
            "case_index": case_index,
            "name": case["name"],
            "example_count": len(example_reports),
            "exact_count": sum(x["exact"] for x in example_reports),
            "exact_rate": sum(x["exact"] for x in example_reports)/len(example_reports),
            "mean_accuracy": sum(x["accuracy"] for x in example_reports)/len(example_reports),
            "examples": example_reports,
        })
    all_examples = [x for case in reports for x in case["examples"]]
    return {
        "case_count": len(reports),
        "example_count": len(all_examples),
        "exact_count": sum(x["exact"] for x in all_examples),
        "exact_rate": sum(x["exact"] for x in all_examples)/len(all_examples),
        "mean_accuracy": sum(x["accuracy"] for x in all_examples)/len(all_examples),
        "cases": reports,
        "benchmark_scope": "synthetic_fixed_hypotheses",
        "evidence_status": "instrumentation_benchmark",
    }

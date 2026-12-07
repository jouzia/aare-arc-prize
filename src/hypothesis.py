"""Composable, parameter-free transformation hypotheses and training-demo audit.

Search is deliberately bounded and only considers listed geometric transforms.
It does not access ARC test targets or promote evidence status.
"""
from dataclasses import dataclass
from itertools import product
from typing import Callable

from .evaluator import evaluate, validate_grid
from .primitives import (
    flip_horizontal, flip_vertical, rotate_clockwise,
    rotate_counterclockwise, rotate_half_turn,
)

OPERATIONS: dict[str, Callable] = {
    "flip_horizontal": flip_horizontal,
    "flip_vertical": flip_vertical,
    "rotate_clockwise": rotate_clockwise,
    "rotate_counterclockwise": rotate_counterclockwise,
    "rotate_half_turn": rotate_half_turn,
}


@dataclass(frozen=True)
class Hypothesis:
    operations: tuple[str, ...]

    @property
    def name(self) -> str:
        return "identity" if not self.operations else " -> ".join(self.operations)

    @property
    def complexity(self) -> int:
        return len(self.operations)

    def apply(self, grid):
        result = validate_grid(grid)
        for name in self.operations:
            if name not in OPERATIONS:
                raise ValueError(f"Unknown operation: {name}")
            result = OPERATIONS[name](result)
        return result


def generate_hypotheses(max_depth: int = 2) -> list[Hypothesis]:
    """Enumerate a deterministic bounded set of operator sequences."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 0 <= max_depth <= 3:
        raise ValueError("max_depth must be an integer from 0 through 3")
    names = tuple(OPERATIONS)
    candidates = [Hypothesis(())]
    for depth in range(1, max_depth + 1):
        candidates.extend(Hypothesis(seq) for seq in product(names, repeat=depth))
    return candidates


def audit_hypothesis(hypothesis: Hypothesis, demonstrations: list[dict]) -> dict:
    """Evaluate a candidate only on explicitly supplied input/output demonstrations."""
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    results = []
    for index, pair in enumerate(demonstrations):
        if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
            raise ValueError("Each demonstration must contain input and output grids")
        prediction = hypothesis.apply(pair["input"])
        target = validate_grid(pair["output"])
        dimension_mismatch = (
            len(prediction) != len(target) or len(prediction[0]) != len(target[0]))
        if dimension_mismatch:
            exact = False
            mismatch_count = len(target) * len(target[0])
            total_cells = mismatch_count
            accuracy = 0.0
        else:
            metrics = evaluate(prediction, target)
            exact = metrics.exact
            mismatch_count = metrics.mismatch_count
            total_cells = metrics.total_cells
            accuracy = metrics.accuracy
        results.append({
            "demonstration": index,
            "exact": exact,
            "mismatch_count": mismatch_count,
            "total_cells": total_cells,
            "accuracy": accuracy,
            "dimension_mismatch": dimension_mismatch,
            "prediction": prediction,
        })
    exact_count = sum(item["exact"] for item in results)
    mean_accuracy = sum(item["accuracy"] for item in results) / len(results)
    return {
        "hypothesis": hypothesis.name,
        "operations": list(hypothesis.operations),
        "complexity": hypothesis.complexity,
        "demonstration_count": len(results),
        "exact_demonstrations": exact_count,
        "all_exact": exact_count == len(results),
        "mean_cell_accuracy": mean_accuracy,
        "results": results,
        "evidence_status": "hypothesis",
        "split": "training_demonstrations",
    }


def search_hypotheses(demonstrations: list[dict], max_depth: int = 2) -> list[dict]:
    """Search a bounded transform space; sort by fit, accuracy, then simplicity."""
    audits = [audit_hypothesis(h, demonstrations) for h in generate_hypotheses(max_depth)]
    audits.sort(key=lambda a: (-a["exact_demonstrations"], -a["mean_cell_accuracy"], a["complexity"], a["hypothesis"]))
    return audits

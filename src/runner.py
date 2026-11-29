"""Run a strategy on a task input and optionally evaluate against target."""
from typing import Any
from .strategy import run_strategy
from .evaluator import evaluate

def run_case(strategy: Any, input_grid: list[list[int]], target_grid: list[list[int]] | None = None) -> dict[str, Any]:
    prediction=run_strategy(strategy, input_grid)
    result={"strategy":strategy.name, "prediction":prediction}
    if target_grid is not None:
        metrics=evaluate(prediction,target_grid)
        result["evaluation"]={
            "exact":metrics.exact,
            "mismatch_count":metrics.mismatch_count,
            "total_cells":metrics.total_cells,
            "accuracy":metrics.accuracy
        }
    return result

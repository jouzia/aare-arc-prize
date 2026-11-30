"""Minimal strategy contract for AARE."""
from typing import Protocol
from .evaluator import Grid, validate_grid

class Strategy(Protocol):
    name: str
    def solve(self, input_grid: Grid) -> Grid: ...

def run_strategy(strategy: Strategy, input_grid: Grid) -> Grid:
    validated_input=validate_grid(input_grid)
    output=validate_grid(strategy.solve(validated_input))
    if len(output)!=len(validated_input) or len(output[0])!=len(validated_input[0]):
        raise ValueError("Strategy must preserve grid dimensions.")
    return output

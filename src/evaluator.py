"""Exact-grid ARC evaluator and utility metrics."""
from dataclasses import dataclass
from typing import Any

Grid = list[list[int]]

@dataclass
class Evaluation:
    exact: bool
    mismatch_count: int
    total_cells: int
    accuracy: float

def validate_grid(grid: Any) -> Grid:
    if not isinstance(grid, list) or not grid or not all(isinstance(r, list) and r for r in grid):
        raise ValueError("Grid must be a non-empty list of non-empty rows.")
    width=len(grid[0])
    if any(len(r)!=width for r in grid):
        raise ValueError("Grid rows must have equal lengths.")
    if any(not isinstance(v,int) or isinstance(v,bool) or not 0<=v<=9 for r in grid for v in r):
        raise ValueError("Grid cells must be integer ARC colours from 0 through 9.")
    return grid

def evaluate(prediction: Grid, target: Grid) -> Evaluation:
    p=validate_grid(prediction); t=validate_grid(target)
    if len(p)!=len(t) or len(p[0])!=len(t[0]):
        raise ValueError("Prediction and target dimensions differ.")
    total=len(t)*len(t[0])
    mismatches=sum(p[r][c]!=t[r][c] for r in range(len(t)) for c in range(len(t[0])))
    return Evaluation(mismatches==0,mismatches,total,(total-mismatches)/total)

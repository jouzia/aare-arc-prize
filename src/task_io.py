"""Safe helpers to parse individual ARC task JSON records."""
import json
from pathlib import Path
from typing import Any

def load_task_json(path: str | Path) -> dict[str, Any]:
    # utf-8-sig accepts normal UTF-8 and PowerShell's UTF-8 BOM output.
    with open(path, "r", encoding="utf-8-sig") as f:
        obj=json.load(f)
    if not isinstance(obj,dict) or "train" not in obj or "test" not in obj:
        raise ValueError("Expected ARC task JSON with train and test arrays.")
    if not isinstance(obj["train"],list) or not isinstance(obj["test"],list):
        raise ValueError("ARC train and test fields must be arrays.")
    return obj

def validate_pair(pair: dict[str, Any], require_output: bool = False) -> None:
    if not isinstance(pair,dict) or "input" not in pair:
        raise ValueError("Each ARC pair must contain input.")
    if require_output and "output" not in pair:
        raise ValueError("Training pairs must contain output.")
    _validate_grid(pair["input"])
    if "output" in pair:
        _validate_grid(pair["output"])

def _validate_grid(grid: Any) -> None:
    if not isinstance(grid,list) or not grid or any(not isinstance(row,list) or not row for row in grid):
        raise ValueError("Grid must be nonempty and rectangular.")
    width=len(grid[0])
    if any(len(row)!=width for row in grid):
        raise ValueError("Grid must be rectangular.")
    if any(not isinstance(cell,int) or isinstance(cell,bool) or not 0<=cell<=9 for row in grid for cell in row):
        raise ValueError("ARC cells must be integer colour values from 0 through 9.")

def task_pairs(task: dict[str, Any]):
    for pair in task["train"]:
        validate_pair(pair, require_output=True)
    for pair in task["test"]:
        validate_pair(pair, require_output=False)
    return task["train"],task["test"]

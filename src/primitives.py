"""Small deterministic grid primitives for composable ARC hypotheses.

These functions are deliberately task-agnostic. They do not infer a rule or
select a transformation; hypothesis search and audit layers should compose them.
"""
from copy import deepcopy


def _validate_grid(grid):
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) and row for row in grid):
        raise ValueError("grid must be a non-empty rectangular list of lists")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise ValueError("grid must be rectangular")
    for row in grid:
        for cell in row:
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise ValueError("grid cells must be integers from 0 to 9")
    return len(grid), width


def copy_grid(grid):
    _validate_grid(grid)
    return deepcopy(grid)


def rotate_clockwise(grid):
    _validate_grid(grid)
    return [list(row) for row in zip(*grid[::-1])]


def rotate_counterclockwise(grid):
    _validate_grid(grid)
    return [list(row) for row in zip(*grid)][::-1]


def rotate_half_turn(grid):
    _validate_grid(grid)
    return [row[::-1] for row in grid[::-1]]


def flip_horizontal(grid):
    _validate_grid(grid)
    return [row[::-1] for row in grid]


def flip_vertical(grid):
    _validate_grid(grid)
    return grid[::-1]


def recolor(grid, mapping):
    _validate_grid(grid)
    if not isinstance(mapping, dict):
        raise ValueError("mapping must be a dictionary")
    for source, target in mapping.items():
        for value in (source, target):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 9:
                raise ValueError("mapping colours must be integers from 0 to 9")
    return [[mapping.get(cell, cell) for cell in row] for row in grid]


def crop_nonzero(grid):
    """Crop to the bounding box of nonzero cells; return a copy if all-zero."""
    height, width = _validate_grid(grid)
    cells = [(r, c) for r in range(height) for c in range(width) if grid[r][c] != 0]
    if not cells:
        return copy_grid(grid)
    min_r = min(r for r, _ in cells)
    max_r = max(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    max_c = max(c for _, c in cells)
    return [row[min_c:max_c + 1] for row in grid[min_r:max_r + 1]]


def translate(grid, row_offset, col_offset, fill=0):
    """Translate a grid within its original dimensions; cells shifted out are lost."""
    height, width = _validate_grid(grid)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (row_offset, col_offset)):
        raise ValueError("offsets must be integers")
    if isinstance(fill, bool) or not isinstance(fill, int) or not 0 <= fill <= 9:
        raise ValueError("fill must be an integer from 0 to 9")
    out = [[fill for _ in range(width)] for _ in range(height)]
    for r in range(height):
        for c in range(width):
            nr, nc = r + row_offset, c + col_offset
            if 0 <= nr < height and 0 <= nc < width:
                out[nr][nc] = grid[r][c]
    return out

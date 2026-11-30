"""Deterministic object extraction for ARC grids.

Objects are connected same-colour components; background is configurable.
No task rule is inferred by this module.
"""
from collections import deque
from .evaluator import validate_grid


def extract_objects(grid, background=0, connectivity=4):
    """Return same-colour connected components, sorted by top-left then colour.

    Each object contains colour, cells, size, bbox (inclusive coordinates),
    height, width, and a local grid representation.
    """
    grid = validate_grid(grid)
    if isinstance(background, bool) or not isinstance(background, int) or not 0 <= background <= 9:
        raise ValueError("background must be an ARC colour from 0 to 9")
    if connectivity not in (4, 8) or isinstance(connectivity, bool):
        raise ValueError("connectivity must be 4 or 8")
    h, w = len(grid), len(grid[0])
    visited = set()
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    objects = []
    for r in range(h):
        for c in range(w):
            colour = grid[r][c]
            if colour == background or (r, c) in visited:
                continue
            queue = deque([(r, c)])
            visited.add((r, c))
            cells = []
            while queue:
                cr, cc = queue.popleft()
                cells.append((cr, cc))
                for dr, dc in offsets:
                    nr, nc = cr + dr, cc + dc
                    if (0 <= nr < h and 0 <= nc < w and
                        grid[nr][nc] == colour and (nr, nc) not in visited):
                        visited.add((nr, nc))
                        queue.append((nr, nc))
            cells.sort()
            minr = min(x[0] for x in cells); maxr = max(x[0] for x in cells)
            minc = min(x[1] for x in cells); maxc = max(x[1] for x in cells)
            local = [[background for _ in range(maxc-minc+1)] for _ in range(maxr-minr+1)]
            for cr, cc in cells:
                local[cr-minr][cc-minc] = colour
            objects.append({
                "colour": colour, "cells": cells, "size": len(cells),
                "bbox": (minr, minc, maxr, maxc),
                "height": maxr-minr+1, "width": maxc-minc+1,
                "grid": local,
            })
    objects.sort(key=lambda obj: (obj["bbox"][0], obj["bbox"][1], obj["colour"], obj["bbox"][2], obj["bbox"][3]))
    return objects


def object_mask(grid, cells, background=0):
    """Return a full-size grid retaining only the specified object cells."""
    grid = validate_grid(grid)
    if isinstance(background, bool) or not isinstance(background, int) or not 0 <= background <= 9:
        raise ValueError("background must be an ARC colour from 0 to 9")
    if not isinstance(cells, (list, tuple, set)):
        raise ValueError("cells must be a collection of coordinate pairs")
    h, w = len(grid), len(grid[0])
    selected = set()
    for cell in cells:
        if (not isinstance(cell, (list, tuple)) or len(cell) != 2 or
            any(isinstance(x, bool) or not isinstance(x, int) for x in cell)):
            raise ValueError("each cell must be an integer coordinate pair")
        r, c = cell
        if not (0 <= r < h and 0 <= c < w):
            raise ValueError("cell coordinate is outside grid bounds")
        selected.add((r, c))
    return [[grid[r][c] if (r, c) in selected else background for c in range(w)] for r in range(h)]

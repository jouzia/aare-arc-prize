"""General grid-construction operators for dimension-changing ARC hypotheses.

The operators assemble larger grids from input-derived tiles. They are
parameterized and task-agnostic; no task identifiers or example answers are
embedded in the implementation.
"""
from .evaluator import evaluate, validate_grid
from .primitives import flip_horizontal, flip_vertical, rotate_half_turn

ALTERNATE_TRANSFORMS = {
    "flip_horizontal": flip_horizontal,
    "flip_vertical": flip_vertical,
    "rotate_half_turn": rotate_half_turn,
}


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def repeat_grid(grid, row_repeats, col_repeats):
    """Repeat an unchanged input grid in a rectangular block arrangement."""
    grid = validate_grid(grid)
    row_repeats = _positive_int(row_repeats, "row_repeats")
    col_repeats = _positive_int(col_repeats, "col_repeats")
    return [
        [cell for _ in range(col_repeats) for cell in row]
        for _ in range(row_repeats)
        for row in grid
    ]


def checkerboard_tile(
        grid, row_repeats, col_repeats, alternate="flip_horizontal",
        pattern="checkerboard"):
    """Tile a grid with checkerboard or axis-specific stripe alternation."""
    grid = validate_grid(grid)
    row_repeats = _positive_int(row_repeats, "row_repeats")
    col_repeats = _positive_int(col_repeats, "col_repeats")
    if alternate not in ALTERNATE_TRANSFORMS:
        raise ValueError(f"Unknown alternate transform: {alternate}")
    if pattern not in {"checkerboard", "row_stripes", "column_stripes"}:
        raise ValueError(f"Unknown tiling pattern: {pattern}")

    transform = ALTERNATE_TRANSFORMS[alternate]
    tile_rows = []
    for block_row in range(row_repeats):
        transformed_tiles = []
        for block_col in range(col_repeats):
            if pattern == "checkerboard":
                transformed = (block_row + block_col) % 2 == 1
            elif pattern == "row_stripes":
                transformed = block_row % 2 == 1
            else:
                transformed = block_col % 2 == 1
            tile = transform(grid) if transformed else grid
            transformed_tiles.append(tile)
        for inner_row in range(len(grid)):
            tile_rows.append([
                cell
                for tile in transformed_tiles
                for cell in tile[inner_row]
            ])
    return tile_rows


def masked_self_tile(grid, background=0):
    """Place a copy of the input in each macro-cell selected by its own value.

    A non-background input cell activates the corresponding output tile. An
    inactive macro-cell is filled with the background colour.
    """
    grid = validate_grid(grid)
    if isinstance(background, bool) or not isinstance(background, int) or not 0 <= background <= 9:
        raise ValueError("background must be an integer from 0 to 9")
    height, width = len(grid), len(grid[0])
    output = [[background for _ in range(width * width)] for _ in range(height * height)]
    for macro_row in range(height):
        for macro_col in range(width):
            if grid[macro_row][macro_col] == background:
                continue
            for inner_row in range(height):
                start_row = macro_row * height + inner_row
                start_col = macro_col * width
                output[start_row][start_col:start_col + width] = grid[inner_row][:]
    return output


def apply_expansion_rule(grid, rule):
    """Apply a serialized grid-expansion rule."""
    if not isinstance(rule, dict):
        raise ValueError("rule must be a dictionary")
    kind = rule.get("kind")
    if kind == "repeat_grid":
        return repeat_grid(grid, rule["row_repeats"], rule["col_repeats"])
    if kind == "checkerboard_tile":
        return checkerboard_tile(
            grid, rule["row_repeats"], rule["col_repeats"],
            rule.get("alternate", "flip_horizontal"),
            rule.get("pattern", "checkerboard"))
    if kind == "masked_self_tile":
        return masked_self_tile(grid, rule.get("background", 0))
    raise ValueError(f"Unknown expansion rule kind: {kind}")


def audit_expansion_rule(rule, demonstrations):
    """Audit one expansion rule against explicitly supplied demonstrations."""
    if not demonstrations:
        raise ValueError("At least one demonstration is required")
    results = []
    for index, pair in enumerate(demonstrations):
        prediction = validate_grid(apply_expansion_rule(pair["input"], rule))
        target = validate_grid(pair["output"])
        dimension_mismatch = (
            len(prediction) != len(target) or len(prediction[0]) != len(target[0]))
        if dimension_mismatch:
            exact, accuracy = False, 0.0
            mismatch_count = len(target) * len(target[0])
        else:
            metrics = evaluate(prediction, target)
            exact, accuracy = metrics.exact, metrics.accuracy
            mismatch_count = metrics.mismatch_count
        results.append({
            "demonstration": index,
            "exact": exact,
            "accuracy": accuracy,
            "mismatch_count": mismatch_count,
            "dimension_mismatch": dimension_mismatch,
            "prediction": prediction,
        })
    exact_count = sum(item["exact"] for item in results)
    return {
        "rule": dict(rule),
        "rule_type": "grid_expansion",
        "complexity": 1,
        "demonstration_count": len(results),
        "exact_demonstrations": exact_count,
        "all_exact": exact_count == len(results),
        "mean_accuracy": sum(item["accuracy"] for item in results) / len(results),
        "dimension_mismatch_demonstrations": sum(
            item["dimension_mismatch"] for item in results),
        "results": results,
        "evidence_status": "hypothesis",
        "split": "training_demonstrations",
    }


def search_expansion_rules(demonstrations):
    """Search bounded expansion operators using scale ratios from training pairs."""
    if not demonstrations:
        raise ValueError("At least one demonstration is required")

    ratios = []
    for pair in demonstrations:
        source = validate_grid(pair["input"])
        target = validate_grid(pair["output"])
        if len(target) % len(source) or len(target[0]) % len(source[0]):
            return [], {"candidate_count": 0, "consistent_scale": False}
        ratios.append((len(target) // len(source), len(target[0]) // len(source[0])))

    consistent_scale = len(set(ratios)) == 1
    if not consistent_scale:
        return [], {"candidate_count": 0, "consistent_scale": False}

    row_repeats, col_repeats = ratios[0]
    if row_repeats < 1 or col_repeats < 1:
        return [], {"candidate_count": 0, "consistent_scale": False}

    rules = []
    if (row_repeats, col_repeats) != (1, 1):
        rules.append({
            "kind": "repeat_grid",
            "row_repeats": row_repeats,
            "col_repeats": col_repeats,
        })
        for alternate in ALTERNATE_TRANSFORMS:
            for pattern in ("checkerboard", "row_stripes", "column_stripes"):
                rules.append({
                    "kind": "checkerboard_tile",
                    "row_repeats": row_repeats,
                    "col_repeats": col_repeats,
                    "alternate": alternate,
                    "pattern": pattern,
                })

    # Self-tiling is applicable when output block dimensions equal input dimensions.
    if ((row_repeats > 1 or col_repeats > 1)
            and (row_repeats, col_repeats) == (
                len(demonstrations[0]["input"]),
                len(demonstrations[0]["input"][0]))):
        rules.extend({"kind": "masked_self_tile", "background": colour}
                     for colour in range(10))

    audits = [audit_expansion_rule(rule, demonstrations) for rule in rules]
    audits.sort(key=lambda item: (
        -item["exact_demonstrations"],
        -item["mean_accuracy"],
        item["complexity"],
        repr(item["rule"]),
    ))
    return audits, {
        "candidate_count": len(rules),
        "consistent_scale": True,
        "row_repeats": row_repeats,
        "col_repeats": col_repeats,
        "exact_fit_count": sum(item["all_exact"] for item in audits),
    }

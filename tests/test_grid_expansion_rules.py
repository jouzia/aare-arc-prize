import unittest

from src.grid_expansion_rules import (
    apply_expansion_rule,
    checkerboard_tile,
    masked_self_tile,
    repeat_grid,
    search_expansion_rules,
)


class GridExpansionRuleTests(unittest.TestCase):
    def test_repeat_grid(self):
        self.assertEqual(
            repeat_grid([[1, 2], [3, 4]], 2, 2),
            [[1, 2, 1, 2], [3, 4, 3, 4],
             [1, 2, 1, 2], [3, 4, 3, 4]],
        )

    def test_checkerboard_horizontal_reflection(self):
        self.assertEqual(
            checkerboard_tile([[1, 2], [3, 4]], 2, 2),
            [[1, 2, 2, 1], [3, 4, 4, 3],
             [2, 1, 1, 2], [4, 3, 3, 4]],
        )

    def test_row_striped_horizontal_reflection(self):
        source = [[1, 2], [3, 4]]
        self.assertEqual(
            checkerboard_tile(source, 3, 3, "flip_horizontal", "row_stripes"),
            [[1, 2, 1, 2, 1, 2],
             [3, 4, 3, 4, 3, 4],
             [2, 1, 2, 1, 2, 1],
             [4, 3, 4, 3, 4, 3],
             [1, 2, 1, 2, 1, 2],
             [3, 4, 3, 4, 3, 4]],
        )

    def test_column_striped_vertical_reflection(self):
        source = [[1, 2], [3, 4]]
        self.assertEqual(
            checkerboard_tile(source, 2, 3, "flip_vertical", "column_stripes"),
            [[1, 2, 1, 2, 1, 2],
             [3, 4, 3, 4, 3, 4],
             [3, 4, 3, 4, 3, 4],
             [1, 2, 1, 2, 1, 2]],
        )

    def test_search_finds_row_striped_rule(self):
        source = [[1, 2], [3, 4]]
        target = checkerboard_tile(source, 3, 3, "flip_horizontal", "row_stripes")
        candidates, _ = search_expansion_rules([
            {"input": source, "output": target}
        ])
        exact = [item for item in candidates if item["all_exact"]]
        self.assertTrue(exact)
        self.assertEqual(exact[0]["rule"]["kind"], "checkerboard_tile")
        self.assertEqual(exact[0]["rule"]["pattern"], "row_stripes")
        self.assertEqual(exact[0]["rule"]["alternate"], "flip_horizontal")

    def test_masked_self_tile(self):
        self.assertEqual(
            masked_self_tile([[1, 0], [0, 2]]),
            [[1, 0, 0, 0],
             [0, 2, 0, 0],
             [0, 0, 1, 0],
             [0, 0, 0, 2]],
        )

    def test_apply_serialized_rule(self):
        rule = {
            "kind": "checkerboard_tile",
            "row_repeats": 2,
            "col_repeats": 2,
            "alternate": "flip_horizontal",
        }
        self.assertEqual(
            apply_expansion_rule([[1, 2]], rule),
            [[1, 2, 2, 1], [2, 1, 1, 2]],
        )

    def test_search_finds_checkerboard_rule(self):
        source = [[1, 2], [3, 4]]
        target = checkerboard_tile(source, 3, 3, "flip_horizontal")
        candidates, diagnostics = search_expansion_rules([
            {"input": source, "output": target}
        ])
        self.assertTrue(candidates[0]["all_exact"])
        self.assertEqual(candidates[0]["rule"]["kind"], "checkerboard_tile")
        self.assertEqual(candidates[0]["rule"]["alternate"], "flip_horizontal")
        self.assertEqual(diagnostics["row_repeats"], 3)
        self.assertEqual(diagnostics["col_repeats"], 3)

    def test_search_finds_masked_self_tile(self):
        source = [[1, 0], [0, 2]]
        target = masked_self_tile(source)
        candidates, diagnostics = search_expansion_rules([
            {"input": source, "output": target}
        ])
        exact = [item for item in candidates if item["all_exact"]]
        self.assertTrue(exact)
        self.assertEqual(exact[0]["rule"], {
            "kind": "masked_self_tile", "background": 0
        })
        self.assertGreaterEqual(diagnostics["exact_fit_count"], 1)

    def test_search_does_not_generate_identity_scale_self_tile(self):
        candidates, diagnostics = search_expansion_rules([
            {"input": [[2]], "output": [[2]]}
        ])
        self.assertEqual(candidates, [])
        self.assertEqual(diagnostics["candidate_count"], 0)
        self.assertTrue(diagnostics["consistent_scale"])

    def test_rejects_invalid_repeat_parameters(self):
        with self.assertRaises(ValueError):
            repeat_grid([[1]], 0, 1)
        with self.assertRaises(ValueError):
            checkerboard_tile([[1]], True, 1)

    def test_rejects_unknown_rule(self):
        with self.assertRaises(ValueError):
            apply_expansion_rule([[1]], {"kind": "unknown"})


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch
from src.nested_generalization import discover_and_validate
from src.grid_expansion_rules import checkerboard_tile, masked_self_tile


class NestedGeneralizationTests(unittest.TestCase):
    def setUp(self):
        self.demos = [
            {"input": [[1]], "output": [[1]]},
            {"input": [[2]], "output": [[2]]},
        ]

    def test_requires_two_demonstrations(self):
        with self.assertRaises(ValueError):
            discover_and_validate(self.demos[:1])

    def test_rejects_invalid_beam(self):
        with self.assertRaises(ValueError):
            discover_and_validate(self.demos, beam_width=0)

    def test_fold_count_and_protocol(self):
        report = discover_and_validate(self.demos, beam_width=1)
        self.assertEqual(report["fold_count"], 2)
        self.assertEqual(report["validation_protocol"], "nested_discovery_leave_one_out")

    def test_outputs_fold_predictions(self):
        report = discover_and_validate(self.demos, beam_width=1)
        self.assertEqual(len(report["folds"]), 2)
        self.assertIn("prediction", report["folds"][0])

    def test_dimension_mismatch_in_held_out_fold_is_scored_not_fatal(self):
        candidate = {
            "sequence": [{"condition": "single_object", "selector": "largest", "action": "retain"}],
            "exact_demonstrations": 1,
            "all_exact": True,
            "mean_accuracy": 1.0,
        }
        dimension_mismatch_demos = [
            {"input": [[1]], "output": [[1, 1], [1, 1]]},
            {"input": [[2]], "output": [[2, 2], [2, 2]]},
        ]
        with patch("src.nested_generalization.search_sequences_with_diagnostics", return_value=([candidate], {"beam_width": 1, "single_step_candidate_count": 1, "first_stage_retained_count": 1, "two_step_composition_count": 1, "two_step_exact_fit_count_before_final_truncation": 1, "returned_candidate_count": 1, "returned_exact_fit_count": 1, "best_exact_demonstrations": 1, "best_mean_accuracy": 1.0})), \
             patch("src.nested_generalization.apply_sequence", return_value=[[1]]):
            report = discover_and_validate(dimension_mismatch_demos, beam_width=1)
        self.assertEqual(report["fold_count"], 2)
        for fold in report["folds"]:
            self.assertFalse(fold["held_out_exact"])
            self.assertEqual(fold["held_out_accuracy"], 0.0)
            self.assertTrue(fold["held_out_dimension_mismatch"])

    def test_abstains_when_no_candidate_exactly_fits_training_fold(self):
        candidate = {
            "sequence": [{"condition": "multiple_colours", "selector": "bottommost", "action": "erase"}],
            "exact_demonstrations": 0,
            "all_exact": False,
            "mean_accuracy": 0.75,
        }
        non_geometric_demos = [
            {"input": [[1, 2], [3, 4]], "output": [[9, 8], [7, 6]]},
            {"input": [[5, 6], [7, 8]], "output": [[0, 1], [2, 3]]},
        ]
        with patch("src.nested_generalization.search_sequences_with_diagnostics", return_value=([candidate], {"beam_width": 1, "single_step_candidate_count": 1, "first_stage_retained_count": 1, "two_step_composition_count": 1, "two_step_exact_fit_count_before_final_truncation": 0, "returned_candidate_count": 1, "returned_exact_fit_count": 0, "best_exact_demonstrations": 0, "best_mean_accuracy": 0.75})), \
             patch("src.nested_generalization.apply_sequence",
                   side_effect=AssertionError("rejected candidate must not be applied")):
            report = discover_and_validate(non_geometric_demos, beam_width=1)
        self.assertEqual(report["candidate_accepted_fold_count"], 0)
        self.assertEqual(report["candidate_abstained_fold_count"], 2)
        self.assertEqual(report["candidate_acceptance_rate"], 0.0)
        for fold in report["folds"]:
            self.assertFalse(fold["candidate_accepted"])
            self.assertIsNone(fold["selected_sequence"])
            self.assertIsNone(fold["prediction"])
            self.assertEqual(fold["candidate_rejection_reason"],
                             "no_returned_candidate_exactly_fits_all_training_demonstrations")
            self.assertEqual(fold["held_out_accuracy"], 0.0)

    def test_fold_reports_search_diagnostics(self):
        report = discover_and_validate(self.demos, beam_width=2)
        diagnostics = report["folds"][0]["search_diagnostics"]
        self.assertEqual(report["beam_width"], 2)
        self.assertEqual(diagnostics["beam_width"], 2)
        self.assertGreater(diagnostics["single_step_candidate_count"], 0)
        self.assertEqual(diagnostics["first_stage_retained_count"], 2)
        self.assertGreater(diagnostics["two_step_composition_count"], 0)
        self.assertLessEqual(diagnostics["returned_candidate_count"], 2)

    def test_nested_discovery_selects_geometric_rotation(self):
        demos = [
            {"input": [[1, 2], [3, 4]], "output": [[3, 1], [4, 2]]},
            {"input": [[5, 6], [7, 8]], "output": [[7, 5], [8, 6]]},
        ]
        report = discover_and_validate(demos, beam_width=1)
        self.assertEqual(report["held_out_exact_count"], 2)
        for fold in report["folds"]:
            self.assertEqual(fold["selected_rule"]["type"], "geometric_transform")
            self.assertEqual(fold["selected_rule"]["operations"], ["rotate_clockwise"])
            self.assertTrue(fold["held_out_exact"])
            self.assertGreaterEqual(
                fold["search_diagnostics"]["geometric_transform_search"]["exact_fit_count"], 1)

    def test_nested_discovery_selects_checkerboard_grid_expansion(self):
        first = [[1, 2], [3, 4]]
        second = [[5, 1], [2, 8]]
        demos = [
            {"input": first, "output": checkerboard_tile(first, 3, 3)},
            {"input": second, "output": checkerboard_tile(second, 3, 3)},
        ]
        report = discover_and_validate(demos, beam_width=1)
        self.assertEqual(report["candidate_accepted_fold_count"], 2)
        for fold in report["folds"]:
            self.assertEqual(fold["selected_rule"]["type"], "grid_expansion")
            self.assertEqual(fold["selected_rule"]["rule"]["kind"], "checkerboard_tile")
            self.assertTrue(fold["held_out_exact"])

    def test_nested_discovery_selects_row_striped_expansion(self):
        first = [[8, 6], [6, 4]]
        second = [[7, 9], [4, 3]]
        demos = [
            {"input": first, "output": checkerboard_tile(
                first, 3, 3, "flip_horizontal", "row_stripes")},
            {"input": second, "output": checkerboard_tile(
                second, 3, 3, "flip_horizontal", "row_stripes")},
        ]
        report = discover_and_validate(demos, beam_width=1)
        self.assertEqual(report["candidate_accepted_fold_count"], 2)
        self.assertEqual(report["held_out_exact_count"], 2)
        for fold in report["folds"]:
            self.assertEqual(fold["selected_rule"]["type"], "grid_expansion")
            self.assertEqual(fold["selected_rule"]["rule"]["pattern"], "row_stripes")
            self.assertEqual(fold["selected_rule"]["rule"]["alternate"], "flip_horizontal")
            self.assertTrue(fold["held_out_exact"])

    def test_nested_discovery_selects_masked_self_tile(self):
        first = [[1, 0], [0, 2]]
        second = [[3, 0], [4, 3]]
        demos = [
            {"input": first, "output": masked_self_tile(first)},
            {"input": second, "output": masked_self_tile(second)},
        ]
        report = discover_and_validate(demos, beam_width=1)
        self.assertEqual(report["candidate_accepted_fold_count"], 2)
        for fold in report["folds"]:
            self.assertEqual(fold["selected_rule"]["type"], "grid_expansion")
            self.assertEqual(fold["selected_rule"]["rule"]["kind"], "masked_self_tile")
            self.assertTrue(fold["held_out_exact"])

    def test_metrics_separate(self):
        report = discover_and_validate(self.demos, beam_width=1)
        for fold in report["folds"]:
            self.assertEqual(fold["training_demonstration_count"], 1)
            self.assertIn("training_all_exact", fold)
            self.assertIn("held_out_exact", fold)

    def test_evidence_scope(self):
        report = discover_and_validate(self.demos, beam_width=1)
        self.assertEqual(report["evidence_status"], "hypothesis_validation")
        self.assertEqual(report["split"], "demonstration_folds")
        self.assertEqual(
            report["search_scope"],
            "bounded_object_sequence_grid_expansion_and_geometric_transform_families")


if __name__ == "__main__":
    unittest.main()

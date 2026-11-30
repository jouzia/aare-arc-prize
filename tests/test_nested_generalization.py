import unittest
from unittest.mock import patch
from src.nested_generalization import discover_and_validate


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
        with patch("src.nested_generalization.search_sequences", return_value=[candidate]), \
             patch("src.nested_generalization.apply_sequence", return_value=[[1]]):
            report = discover_and_validate(self.demos, beam_width=1)
        self.assertEqual(report["fold_count"], 2)
        for fold in report["folds"]:
            self.assertFalse(fold["held_out_exact"])
            self.assertEqual(fold["held_out_accuracy"], 0.0)
            self.assertTrue(fold["held_out_dimension_mismatch"])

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
        self.assertEqual(report["search_scope"], "bounded_two_step_rule_family")

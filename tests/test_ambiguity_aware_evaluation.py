import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ambiguity_aware_evaluation import (
    discover_and_validate_consensus,
    evaluate_training_directory_consensus,
)


class AmbiguityAwareEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.demos = [
            {"input": [[1]], "output": [[9]]},
            {"input": [[2]], "output": [[9]]},
        ]
        self.candidates = [
            {
                "family": "object_sequence",
                "description": {"sequence": [{"action": "candidate_a"}]},
                "apply": lambda grid: [[9]],
            },
            {
                "family": "object_sequence",
                "description": {"sequence": [{"action": "candidate_b"}]},
                "apply": lambda grid: [[9]],
            },
        ]

    def test_emits_prediction_when_all_exact_candidates_agree(self):
        with patch(
            "src.ambiguity_aware_evaluation._discover_exact_candidates",
            return_value=(self.candidates, {"mocked": True}),
        ):
            report = discover_and_validate_consensus(self.demos, beam_width=12)

        self.assertEqual(report["candidate_accepted_fold_count"], 2)
        self.assertEqual(report["candidate_abstained_fold_count"], 0)
        self.assertEqual(report["held_out_exact_count"], 2)
        self.assertEqual(report["prediction_scored_fold_count"], 2)
        self.assertEqual(report["held_out_mean_accuracy"], 1.0)
        for fold in report["folds"]:
            self.assertTrue(fold["candidate_accepted"])
            self.assertTrue(fold["prediction_scored"])
            self.assertEqual(fold["prediction"], [[9]])
            self.assertEqual(fold["unique_held_out_prediction_count"], 1)
            self.assertEqual(fold["exact_fit_candidate_count"], 2)

    def test_abstains_when_exact_fit_candidates_disagree(self):
        candidates = [
            {
                "family": "object_sequence",
                "description": {"sequence": [{"action": "candidate_a"}]},
                "apply": lambda grid: [[1]],
            },
            {
                "family": "object_sequence",
                "description": {"sequence": [{"action": "candidate_b"}]},
                "apply": lambda grid: [[2]],
            },
        ]
        with patch(
            "src.ambiguity_aware_evaluation._discover_exact_candidates",
            return_value=(candidates, {"mocked": True}),
        ):
            report = discover_and_validate_consensus(self.demos, beam_width=12)

        self.assertEqual(report["candidate_accepted_fold_count"], 0)
        self.assertEqual(report["candidate_abstained_fold_count"], 2)
        self.assertEqual(report["prediction_scored_fold_count"], 0)
        self.assertIsNone(report["held_out_mean_accuracy"])
        for fold in report["folds"]:
            self.assertFalse(fold["candidate_accepted"])
            self.assertFalse(fold["prediction_scored"])
            self.assertIsNone(fold["held_out_accuracy"])
            self.assertIsNone(fold["held_out_mismatch_count"])
            self.assertIsNone(fold["prediction"])
            self.assertEqual(fold["unique_held_out_prediction_count"], 2)
            self.assertEqual(
                fold["candidate_rejection_reason"],
                "exact_fit_candidates_disagree_on_held_out_input",
            )

    def test_abstains_when_no_exact_fit_candidate_is_returned(self):
        with patch(
            "src.ambiguity_aware_evaluation._discover_exact_candidates",
            return_value=([], {"mocked": True}),
        ):
            report = discover_and_validate_consensus(self.demos)

        self.assertEqual(report["candidate_accepted_fold_count"], 0)
        self.assertTrue(all(
            fold["candidate_rejection_reason"]
            == "no_returned_candidate_exactly_fits_all_discovery_demonstrations"
            for fold in report["folds"]
        ))
        self.assertTrue(all(not fold["prediction_scored"] for fold in report["folds"]))
        self.assertTrue(all(fold["held_out_accuracy"] is None for fold in report["folds"]))
        self.assertIsNone(report["held_out_mean_accuracy"])

    def test_abstains_if_any_candidate_fails_on_held_out_input(self):
        candidates = [
            {
                "family": "object_sequence",
                "description": {"sequence": [{"action": "valid"}]},
                "apply": lambda grid: [[9]],
            },
            {
                "family": "object_sequence",
                "description": {"sequence": [{"action": "invalid"}]},
                "apply": lambda grid: (_ for _ in ()).throw(ValueError("invalid grid")),
            },
        ]
        with patch(
            "src.ambiguity_aware_evaluation._discover_exact_candidates",
            return_value=(candidates, {"mocked": True}),
        ):
            report = discover_and_validate_consensus(self.demos)

        self.assertEqual(report["candidate_accepted_fold_count"], 0)
        for fold in report["folds"]:
            self.assertEqual(
                fold["candidate_rejection_reason"],
                "one_or_more_exact_fit_candidates_failed_on_held_out_input",
            )
            self.assertEqual(len(fold["candidate_application_errors"]), 1)

    def test_rejects_invalid_beam_and_connectivity(self):
        with self.assertRaises(ValueError):
            discover_and_validate_consensus(self.demos, beam_width=0)
        with self.assertRaises(ValueError):
            discover_and_validate_consensus(self.demos, connectivity=6)

    def test_protocol_records_target_is_not_used_for_selection(self):
        with patch(
            "src.ambiguity_aware_evaluation._discover_exact_candidates",
            return_value=(self.candidates, {"mocked": True}),
        ):
            report = discover_and_validate_consensus(self.demos)
        self.assertFalse(report["candidate_selection_uses_held_out_target"])
        self.assertTrue(report["held_out_input_used_for_candidate_prediction_comparison"])
        self.assertFalse(report["test_inputs_accessed"])
        self.assertFalse(report["test_targets_accessed"])
        self.assertEqual(
            report["validation_protocol"],
            "ambiguity_aware_nested_discovery_leave_one_out",
        )


    def test_held_out_output_is_read_after_candidate_prediction(self):
        events = []

        class OrderedPair(dict):
            def __getitem__(self, key):
                if key == "output":
                    self.assert_prediction_preceded_target()
                return super().__getitem__(key)

            @staticmethod
            def assert_prediction_preceded_target():
                if not events or events[-1] != "candidate_prediction":
                    raise AssertionError("held-out output accessed before prediction decision")

        demos = [
            OrderedPair({"input": [[1]], "output": [[9]]}),
            OrderedPair({"input": [[2]], "output": [[9]]}),
        ]
        candidates = [{
            "family": "object_sequence",
            "description": {"sequence": [{"action": "candidate"}]},
            "apply": lambda grid: (events.append("candidate_prediction") or [[9]]),
        }]
        with patch(
            "src.ambiguity_aware_evaluation._discover_exact_candidates",
            return_value=(candidates, {"mocked": True}),
        ):
            report = discover_and_validate_consensus(demos)

        self.assertEqual(report["candidate_accepted_fold_count"], 2)
        self.assertEqual(events.count("candidate_prediction"), 2)

    def test_dataset_evaluator_ignores_test_member(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "task.json"
            path.write_text(json.dumps({
                "train": self.demos,
                "test": "deliberately malformed and never accessed",
            }), encoding="utf-8")
            with patch(
                "src.ambiguity_aware_evaluation._discover_exact_candidates",
                return_value=(self.candidates, {"mocked": True}),
            ):
                report = evaluate_training_directory_consensus(
                    path, beam_width=12
                )
        self.assertEqual(report["tasks_evaluated"], 1)
        self.assertEqual(report["fold_count"], 2)
        self.assertEqual(report["prediction_scored_fold_count"], 2)
        self.assertFalse(report["test_inputs_accessed"])
        self.assertFalse(report["test_targets_accessed"])

    def test_dataset_limit_validation(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "task.json"
            path.write_text(json.dumps({"train": self.demos}), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_training_directory_consensus(path, limit_tasks=0)


if __name__ == "__main__":
    unittest.main()

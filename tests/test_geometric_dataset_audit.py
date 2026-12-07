import json
import tempfile
import unittest
from pathlib import Path

from src.geometric_dataset_audit import audit_geometric_training_dataset


class GeometricDatasetAuditTests(unittest.TestCase):
    def test_nested_audit_reads_only_training_demonstrations(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "arc_training.json"
            task = {
                "train": [
                    {"input": [[1, 2], [3, 4]], "output": [[1, 2], [3, 4]]},
                    {"input": [[5, 6], [7, 8]], "output": [[5, 6], [7, 8]]},
                ],
                "test": "intentionally malformed and must remain untouched",
            }
            source.write_text(json.dumps({"task_identity": task}), encoding="utf-8")

            report = audit_geometric_training_dataset(source)

        self.assertEqual(report["tasks_evaluated"], 1)
        self.assertEqual(report["fold_count"], 2)
        self.assertEqual(report["geometric_candidate_accepted_fold_count"], 2)
        self.assertEqual(report["geometric_held_out_exact_count"], 2)
        self.assertEqual(report["data_scope"], "training_demonstrations_only")
        self.assertFalse(report["test_targets_accessed"])
        self.assertFalse(report["test_inputs_accessed"])
        for fold in report["task_results"][0]["folds"]:
            self.assertTrue(fold["candidate_accepted"])
            self.assertTrue(fold["held_out_exact"])
            self.assertIsNotNone(fold["selected_hypothesis"])

    def test_reports_all_exact_fit_candidates_without_using_held_out_to_select(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "arc_training.json"
            identical_grid = [[1, 1], [1, 1]]
            source.write_text(json.dumps({
                "ambiguous_task": {
                    "train": [
                        {"input": identical_grid, "output": identical_grid},
                        {"input": identical_grid, "output": identical_grid},
                    ],
                    "test": [],
                }
            }), encoding="utf-8")
            report = audit_geometric_training_dataset(source)

        for fold in report["task_results"][0]["folds"]:
            diagnostics = fold["exact_fit_candidate_diagnostics"]
            self.assertEqual(fold["geometric_exact_fit_count"], 31)
            self.assertEqual(len(diagnostics), 31)
            self.assertEqual(fold["held_out_exact_fit_candidate_count"], 31)
            self.assertEqual(fold["selected_hypothesis"], "identity")
            self.assertEqual(
                fold["held_out_exact_fit_candidate_hypotheses"],
                [item["hypothesis"] for item in diagnostics],
            )
            self.assertTrue(all(item["held_out_exact"] for item in diagnostics))
            self.assertEqual(
                len({item["held_out_prediction_sha256"] for item in diagnostics}),
                1,
            )
            self.assertTrue(all(
                len(item["held_out_prediction_sha256"]) == 64
                for item in diagnostics
            ))

    def test_reports_progress_after_each_task(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "arc_training.json"
            source.write_text(json.dumps({
                "task_a": {
                    "train": [
                        {"input": [[1]], "output": [[1]]},
                        {"input": [[2]], "output": [[2]]},
                    ],
                    "test": [],
                },
                "task_b": {
                    "train": [{"input": [[1]], "output": [[1]]}],
                    "test": [],
                },
            }), encoding="utf-8")
            progress = []

            report = audit_geometric_training_dataset(
                source,
                progress_callback=lambda count, task_id, folds: progress.append(
                    (count, task_id, folds)
                ),
            )

        self.assertEqual(progress, [(1, "task_a", 2), (2, "task_b", 0)])
        self.assertEqual(report["tasks_evaluated"], 1)
        self.assertEqual(len(report["tasks_skipped"]), 1)

    def test_skips_tasks_with_fewer_than_two_demonstrations(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "arc_training.json"
            source.write_text(json.dumps({
                "task_one_demo": {
                    "train": [{"input": [[1]], "output": [[1]]}],
                    "test": [],
                }
            }), encoding="utf-8")
            report = audit_geometric_training_dataset(source)

        self.assertEqual(report["tasks_evaluated"], 0)
        self.assertEqual(report["fold_count"], 0)
        self.assertEqual(report["tasks_skipped"][0]["task_id"], "task_one_demo")


if __name__ == "__main__":
    unittest.main()

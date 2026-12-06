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

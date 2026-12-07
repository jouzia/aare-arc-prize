import json
import tempfile
import unittest
from pathlib import Path

from src.dataset_evaluation import evaluate_training_directory, write_report


class DatasetEvaluationTests(unittest.TestCase):
    def _task(self, root, name, train, test=None):
        path = Path(root) / (name + ".json")
        path.write_text(json.dumps({"train": train, "test": test or [{"input": [[9]]}]}),
                        encoding="utf-8")
        return path

    def _identity_train(self):
        return [{"input": [[1]], "output": [[1]]},
                {"input": [[2]], "output": [[2]]}]

    def test_missing_source(self):
        with self.assertRaises(ValueError):
            evaluate_training_directory("missing-aare-source")

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                evaluate_training_directory(root)

    def test_requires_positive_limit(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", self._identity_train())
            with self.assertRaises(ValueError):
                evaluate_training_directory(root, limit_tasks=0)

    def test_skips_single_demo_task(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", [{"input": [[1]], "output": [[1]]}])
            report = evaluate_training_directory(root)
            self.assertEqual(report["tasks_evaluated"], 0)
            self.assertEqual(len(report["tasks_skipped"]), 1)

    def test_evaluates_train_pairs_in_directory(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", self._identity_train())
            report = evaluate_training_directory(root, beam_width=1)
            self.assertEqual(report["tasks_evaluated"], 1)
            self.assertEqual(report["fold_count"], 2)
            self.assertIn("candidate_accepted_fold_count", report)
            self.assertIn("candidate_abstained_fold_count", report)
            self.assertIn("candidate_acceptance_rate", report)

    def test_progress_callback_reports_evaluated_and_skipped_tasks(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", [{"input": [[1]], "output": [[1]]}])
            self._task(root, "b", self._identity_train())
            events = []
            report = evaluate_training_directory(
                root, progress_callback=lambda *event: events.append(event))
            self.assertEqual(events, [(1, "a", 0), (2, "b", 2)])
            self.assertEqual(report["files_considered"], 2)

    def test_official_arc_dictionary_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "arc-agi_training_challenges.json"
            payload = {
                "task_b": {"train": self._identity_train(),
                           "test": [{"input": [[9]], "output": [[8]]}]},
                "task_a": {"train": self._identity_train(),
                           "test": [{"input": [[7]]}]},
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            report = evaluate_training_directory(path, limit_tasks=1, beam_width=1)
            self.assertEqual(report["files_considered"], 1)
            self.assertEqual(report["task_results"][0]["task_id"], "task_a")
            self.assertEqual(report["fold_count"], 2)

    def test_single_task_json_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "single-task.json"
            path.write_text(json.dumps({"train": self._identity_train(),
                                        "test": [{"input": [[9]]}]}), encoding="utf-8")
            report = evaluate_training_directory(path, beam_width=1)
            self.assertEqual(report["task_results"][0]["task_id"], "single-task")

    def test_test_data_is_ignored(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "task.json"
            path.write_text(json.dumps({
                "train": self._identity_train(),
                "test": "deliberately-not-an-array-and-not-read",
            }), encoding="utf-8")
            report = evaluate_training_directory(path, beam_width=1)
            self.assertFalse(report["test_targets_accessed"])
            self.assertFalse(report["test_inputs_accessed"])
            self.assertEqual(report["data_scope"], "training_demonstrations_only")

    def test_sorted_limit(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("b", "a"):
                self._task(root, name, self._identity_train())
            report = evaluate_training_directory(root, limit_tasks=1, beam_width=1)
            self.assertEqual(report["task_results"][0]["task_id"], "a")

    def test_write_report(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "nested" / "report.json"
            write_report({"ok": True}, target)
            self.assertTrue(target.exists())
            self.assertTrue(json.loads(target.read_text(encoding="utf-8"))["ok"])


if __name__ == "__main__":
    unittest.main()

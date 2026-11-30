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

    def test_missing_directory(self):
        with self.assertRaises(ValueError):
            evaluate_training_directory("missing-aare-directory")

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                evaluate_training_directory(root)

    def test_requires_positive_limit(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", [{"input":[[1]],"output":[[1]]},
                                   {"input":[[2]],"output":[[2]]}])
            with self.assertRaises(ValueError):
                evaluate_training_directory(root, limit_tasks=0)

    def test_skips_single_demo_task(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", [{"input":[[1]],"output":[[1]]}])
            report = evaluate_training_directory(root)
            self.assertEqual(report["tasks_evaluated"], 0)
            self.assertEqual(len(report["tasks_skipped"]), 1)

    def test_evaluates_train_pairs(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", [{"input":[[1]],"output":[[1]]},
                                   {"input":[[2]],"output":[[2]]}])
            report = evaluate_training_directory(root, beam_width=1)
            self.assertEqual(report["tasks_evaluated"], 1)
            self.assertEqual(report["fold_count"], 2)

    def test_test_targets_not_accessed_label(self):
        with tempfile.TemporaryDirectory() as root:
            self._task(root, "a", [{"input":[[1]],"output":[[1]]},
                                   {"input":[[2]],"output":[[2]]}],
                       test=[{"input":[[9]],"output":[[8]]}])
            report = evaluate_training_directory(root, beam_width=1)
            self.assertFalse(report["test_targets_accessed"])
            self.assertEqual(report["data_scope"], "training_demonstrations_only")

    def test_sorted_limit(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("b", "a"):
                self._task(root, name, [{"input":[[1]],"output":[[1]]},
                                        {"input":[[2]],"output":[[2]]}])
            report = evaluate_training_directory(root, limit_tasks=1, beam_width=1)
            self.assertEqual(report["task_results"][0]["task_id"], "a")

    def test_write_report(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "nested" / "report.json"
            write_report({"ok": True}, target)
            self.assertTrue(target.exists())
            self.assertTrue(json.loads(target.read_text(encoding="utf-8"))["ok"])

import json, subprocess, sys, tempfile, unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

class CLITests(unittest.TestCase):
    def test_cli_writes_hypothesis_report(self):
        task = {
            "train": [
                {"input": [[1, 0], [0, 1]], "output": [[1, 0], [0, 1]]},
                {"input": [[2]], "output": [[2]]}
            ],
            "test": [{"input": [[3, 0], [0, 3]]}]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            task_path = temp / "synthetic_task.json"
            report_path = temp / "report.json"
            task_path.write_text(json.dumps(task), encoding="utf-8")
            command = [
                sys.executable, "-m", "src.experiment_cli",
                str(task_path), "strategies.identity",
                "--experiment-id", "cli-integration-001",
                "--output", str(report_path)
            ]
            completed = subprocess.run(
                command, cwd=REPO_ROOT, capture_output=True, text=True, check=True
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["experiment_id"], "cli-integration-001")
            self.assertEqual(report["evidence_status"], "hypothesis")
            self.assertEqual(report["split"], "training_demonstrations")
            self.assertEqual(len(report["results"]["training_results"]), 2)
            self.assertEqual(report["results"]["test_input_count"], 1)
            self.assertNotIn("test_predictions", report["results"])
            self.assertIn("hypothesis", completed.stdout)

if __name__ == "__main__":
    unittest.main()

import unittest
from src.synthetic_benchmark import run_synthetic_benchmark


class SyntheticBenchmarkTests(unittest.TestCase):
    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            run_synthetic_benchmark([])

    def test_missing_fields_rejected(self):
        with self.assertRaises(ValueError):
            run_synthetic_benchmark([{"name":"bad"}])

    def test_identity_sequence(self):
        cases=[{"name":"identity","sequence":[{"condition":"single_object","selector":"largest","action":"retain"}],
                "examples":[{"input":[[1]],"output":[[1]]},{"input":[[2]],"output":[[2]]}]}]
        report=run_synthetic_benchmark(cases)
        self.assertEqual(report["exact_rate"],1.0)

    def test_aggregate_counts(self):
        cases=[{"name":"identity","sequence":[{"condition":"single_object","selector":"largest","action":"retain"}],
                "examples":[{"input":[[1]],"output":[[1]]}]}]
        report=run_synthetic_benchmark(cases)
        self.assertEqual(report["case_count"],1)
        self.assertEqual(report["example_count"],1)
        self.assertEqual(report["exact_count"],1)

    def test_case_metrics(self):
        cases=[{"name":"identity","sequence":[{"condition":"single_object","selector":"largest","action":"retain"}],
                "examples":[{"input":[[1]],"output":[[1]]}]}]
        report=run_synthetic_benchmark(cases)
        self.assertEqual(report["cases"][0]["exact_rate"],1.0)

    def test_evidence_scope(self):
        cases=[{"name":"identity","sequence":[{"condition":"single_object","selector":"largest","action":"retain"}],
                "examples":[{"input":[[1]],"output":[[1]]}]}]
        report=run_synthetic_benchmark(cases)
        self.assertEqual(report["benchmark_scope"],"synthetic_fixed_hypotheses")
        self.assertEqual(report["evidence_status"],"instrumentation_benchmark")

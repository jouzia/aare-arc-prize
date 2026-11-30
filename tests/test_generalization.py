import unittest
from src.generalization import leave_one_out_sequence


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        self.demos = [
            {"input": [[1]], "output": [[1]]},
            {"input": [[2]], "output": [[2]]},
        ]
        self.sequence = [{"condition": "single_object", "selector": "largest",
                          "action": "retain"}]

    def test_requires_two_demonstrations(self):
        with self.assertRaises(ValueError):
            leave_one_out_sequence(self.sequence, self.demos[:1])

    def test_requires_sequence(self):
        with self.assertRaises(ValueError):
            leave_one_out_sequence([], self.demos)

    def test_fold_count(self):
        result = leave_one_out_sequence(self.sequence, self.demos)
        self.assertEqual(result["fold_count"], 2)

    def test_identity_rule_generalizes(self):
        result = leave_one_out_sequence(self.sequence, self.demos)
        self.assertEqual(result["held_out_exact_count"], 2)
        self.assertEqual(result["held_out_exact_rate"], 1.0)

    def test_training_and_holdout_separated(self):
        result = leave_one_out_sequence(self.sequence, self.demos)
        for fold in result["folds"]:
            self.assertEqual(fold["training_demonstration_count"], 1)
            self.assertTrue(fold["training_exact"])
            self.assertTrue(fold["held_out_exact"])

    def test_evidence_protocol(self):
        result = leave_one_out_sequence(self.sequence, self.demos)
        self.assertEqual(result["validation_protocol"], "leave_one_demonstration_out")
        self.assertEqual(result["split"], "demonstration_folds")
        self.assertEqual(result["evidence_status"], "hypothesis_validation")

    def test_prediction_reported(self):
        result = leave_one_out_sequence(self.sequence, self.demos)
        self.assertEqual(result["folds"][0]["prediction"], [[1]])

    def test_non_exact_holdout_detected(self):
        demos = [{"input": [[1]], "output": [[1]]},
                 {"input": [[2]], "output": [[3]]}]
        result = leave_one_out_sequence(self.sequence, demos)
        self.assertEqual(result["held_out_exact_count"], 1)
        self.assertLess(result["held_out_exact_rate"], 1.0)

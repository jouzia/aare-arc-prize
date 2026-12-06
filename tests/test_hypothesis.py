import unittest

from src.hypothesis import Hypothesis, audit_hypothesis, generate_hypotheses, search_hypotheses


class HypothesisTests(unittest.TestCase):
    def test_identity_audits_exact(self):
        grid = [[1, 2], [3, 4]]
        audit = audit_hypothesis(Hypothesis(()), [{"input": grid, "output": grid}])
        self.assertTrue(audit["all_exact"])
        self.assertEqual(audit["evidence_status"], "hypothesis")

    def test_rotation_hypothesis(self):
        source = [[1, 2], [3, 4]]
        target = [[3, 1], [4, 2]]
        h = Hypothesis(("rotate_clockwise",))
        self.assertEqual(h.apply(source), target)
        self.assertTrue(audit_hypothesis(h, [{"input": source, "output": target}])["all_exact"])

    def test_composition(self):
        source = [[1, 2], [3, 4]]
        h = Hypothesis(("rotate_clockwise", "rotate_clockwise"))
        self.assertEqual(h.apply(source), [[4, 3], [2, 1]])

    def test_search_finds_exact_and_ranks(self):
        source = [[1, 2], [3, 4]]
        target = [[3, 1], [4, 2]]
        results = search_hypotheses([{"input": source, "output": target}], max_depth=1)
        self.assertTrue(results[0]["all_exact"])
        self.assertEqual(results[0]["hypothesis"], "rotate_clockwise")

    def test_depth_validation(self):
        with self.assertRaises(ValueError):
            generate_hypotheses(4)
        with self.assertRaises(ValueError):
            generate_hypotheses(True)

    def test_empty_demonstrations(self):
        with self.assertRaises(ValueError):
            search_hypotheses([], 1)

    def test_rectangular_rotation_matches_dimensions(self):
        source = [[1, 2, 3]]
        target = [[1], [2], [3]]
        audit = audit_hypothesis(Hypothesis(("rotate_counterclockwise",)), [{"input": source, "output": target}])
        self.assertTrue(audit["all_exact"])

    def test_dimension_mismatch_is_scored_without_aborting_search(self):
        source = [[1, 2, 3]]
        target = [[1, 2, 3, 4]]
        audit = audit_hypothesis(Hypothesis(("rotate_clockwise",)), [{"input": source, "output": target}])
        self.assertFalse(audit["all_exact"])
        self.assertEqual(audit["results"][0]["accuracy"], 0.0)
        self.assertTrue(audit["results"][0]["dimension_mismatch"])


if __name__ == "__main__":
    unittest.main()

import unittest
from src.ambiguity import analyze_candidate_ambiguity, sequence_complexity


class AmbiguityTests(unittest.TestCase):
    def test_empty_candidates_rejected(self):
        with self.assertRaises(ValueError):
            analyze_candidate_ambiguity([])

    def test_tie_count(self):
        candidates = [{"sequence":[{"action":"retain"}],"exact_demonstrations":2,"mean_accuracy":1.0},
                      {"sequence":[{"action":"erase"}],"exact_demonstrations":2,"mean_accuracy":1.0}]
        self.assertEqual(analyze_candidate_ambiguity(candidates)["top_score_tie_count"], 2)

    def test_unique_sequences(self):
        candidates = [{"sequence":[{"action":"retain"}],"exact_demonstrations":1,"mean_accuracy":1.0},
                      {"sequence":[{"action":"erase"}],"exact_demonstrations":0,"mean_accuracy":0.0}]
        self.assertEqual(analyze_candidate_ambiguity(candidates)["distinct_sequence_count"], 2)

    def test_score_gap(self):
        candidates = [{"sequence":[],"exact_demonstrations":2,"mean_accuracy":1.0},
                      {"sequence":[],"exact_demonstrations":1,"mean_accuracy":0.5}]
        self.assertEqual(analyze_candidate_ambiguity(candidates)["score_gap_to_second"]["exact_demonstrations"], 1)

    def test_complexity(self):
        seq=[{"condition":"x","selector":"y","action":"z"}]
        self.assertEqual(sequence_complexity(seq), 4)

    def test_complexity_range(self):
        candidates = [{"sequence":[],"exact_demonstrations":1,"mean_accuracy":1.0},
                      {"sequence":[{"condition":"a","selector":"b","action":"c"}],"exact_demonstrations":0,"mean_accuracy":0.0}]
        self.assertEqual(analyze_candidate_ambiguity(candidates)["complexity_range"], [0,4])

    def test_scope_label(self):
        candidates = [{"sequence":[],"exact_demonstrations":1,"mean_accuracy":1.0}]
        self.assertEqual(analyze_candidate_ambiguity(candidates)["scope"], "retained_candidates_only")

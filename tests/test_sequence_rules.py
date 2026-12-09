import unittest
from src.sequence_rules import apply_sequence, audit_sequence, search_sequences, search_sequences_with_diagnostics

class SequenceRulesTests(unittest.TestCase):
    def test_empty_sequence_rejected(self):
        with self.assertRaises(ValueError): audit_sequence([], [{"input":[[1]],"output":[[1]]}])
    def test_sequential_effect(self):
        seq=[{"condition":"single_object","selector":"largest","action":"recolour_2"},
             {"condition":"single_colour","selector":"largest","action":"recolour_3"}]
        self.assertEqual(apply_sequence([[1]],seq),[[3]])
    def test_sequence_audit(self):
        seq=[{"condition":"single_object","selector":"largest","action":"retain"}]
        audit=audit_sequence(seq,[{"input":[[1]],"output":[[1]]}])
        self.assertTrue(audit["all_exact"])
    def test_dimension_mismatch_is_failed_hypothesis_not_fatal(self):
        seq=[{"condition":"single_object","selector":"largest","action":"retain"}]
        audit=audit_sequence(seq,[{"input":[[1]],"output":[[1,1]]}])
        result=audit["results"][0]
        self.assertFalse(result["exact"])
        self.assertEqual(result["accuracy"],0.0)
        self.assertEqual(result["mismatch_count"],2)
        self.assertTrue(result["dimension_mismatch"])
        self.assertFalse(audit["all_exact"])

    def test_audit_reports_input_output_shapes_and_dimension_mismatches(self):
        demos = [{"input": [[1]], "output": [[1, 1]]}]
        sequence = [{"condition": "single_object", "selector": "largest", "action": "retain"}]
        audit = audit_sequence(sequence, demos)
        self.assertEqual(audit["dimension_mismatch_demonstrations"], 1)
        self.assertEqual(audit["input_output_shapes"], [
            {"demonstration": 0, "input": [1, 1], "output": [1, 2]}
        ])

    def test_invalid_beam(self):
        with self.assertRaises(ValueError): search_sequences([{"input":[[1]],"output":[[1]]}],beam_width=0)
    def test_search_bounded(self):
        result=search_sequences([{"input":[[1]],"output":[[1]]}],beam_width=1)
        self.assertEqual(len(result),1)
    def test_search_diagnostics_expose_both_pruning_stages(self):
        demos = [{"input": [[1]], "output": [[1]]}]
        candidates, diagnostics = search_sequences_with_diagnostics(demos, beam_width=2)
        self.assertEqual(len(candidates), 2)
        self.assertEqual(diagnostics["beam_width"], 2)
        self.assertGreater(diagnostics["single_step_candidate_count"], 0)
        self.assertEqual(diagnostics["first_stage_retained_count"], 2)
        self.assertEqual(
            diagnostics["two_step_composition_count"],
            2 * diagnostics["single_step_candidate_count"])
        self.assertLessEqual(diagnostics["returned_candidate_count"], 2)
        self.assertGreaterEqual(
            diagnostics["two_step_exact_fit_count_before_final_truncation"],
            diagnostics["returned_exact_fit_count"])


    def test_return_all_exact_sequences_returns_pretruncation_exact_fits(self):
        demos = [{"input": [[1]], "output": [[1]]}]
        candidates, diagnostics = search_sequences_with_diagnostics(
            demos, beam_width=1, return_all_exact=True)
        self.assertEqual(
            len(candidates),
            diagnostics["two_step_exact_fit_count_before_final_truncation"],
        )
        self.assertEqual(
            diagnostics["returned_exact_fit_count"],
            diagnostics["two_step_exact_fit_count_before_final_truncation"],
        )
        self.assertTrue(all(item["all_exact"] for item in candidates))
        self.assertTrue(diagnostics["return_all_exact"])

    def test_evidence_label(self):
        seq=[{"condition":"single_object","selector":"largest","action":"retain"}]
        self.assertEqual(audit_sequence(seq,[{"input":[[1]],"output":[[1]]}])["split"],"training_demonstrations")
    def test_two_step_limit(self):
        with self.assertRaises(ValueError): search_sequences([{"input":[[1]],"output":[[1]]}],max_steps=3)

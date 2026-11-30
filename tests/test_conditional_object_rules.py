import unittest
from src.conditional_object_rules import CONDITIONS, condition_matches, apply_conditional_action, audit_conditional_rule

class ConditionalObjectRuleTests(unittest.TestCase):
    def test_count_condition(self):
        self.assertTrue(condition_matches([[1,0,2]],"object_count_2"))
        self.assertFalse(condition_matches([[1,0,2]],"object_count_1"))
    def test_multiple_objects(self):
        self.assertTrue(condition_matches([[1,0,2]],"multiple_objects"))
    def test_colour_diversity(self):
        self.assertTrue(condition_matches([[1,0,2]],"multiple_colours"))
        self.assertFalse(condition_matches([[1,0,1]],"multiple_colours"))
    def test_triggered_action(self):
        self.assertEqual(apply_conditional_action([[1,0,2]],"multiple_objects","leftmost","erase"),[[0,0,2]])
    def test_not_triggered_identity(self):
        self.assertEqual(apply_conditional_action([[1]],"multiple_objects","largest","erase"),[[1]])
    def test_audit(self):
        demos=[{"input":[[1,0,2]],"output":[[0,0,2]]}]
        result=audit_conditional_rule("multiple_objects","leftmost","erase",demos)
        self.assertTrue(result["all_exact"])
        self.assertTrue(result["results"][0]["condition_triggered"])
    def test_validation(self):
        with self.assertRaises(ValueError): condition_matches([[1]],"invalid")
        with self.assertRaises(ValueError): apply_conditional_action([[1]],"invalid","largest","erase")
        with self.assertRaises(ValueError): audit_conditional_rule("multiple_objects","leftmost","erase",[])

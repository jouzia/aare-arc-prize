import unittest
from src.object_action_rules import ACTIONS, apply_object_action, audit_object_action, search_object_actions

class ObjectActionRuleTests(unittest.TestCase):
    def test_retain_selected(self):
        self.assertEqual(apply_object_action([[1,0,2]], "leftmost", "retain"), [[1,0,2]])

    def test_erase_selected(self):
        self.assertEqual(apply_object_action([[1,0,2]], "leftmost", "erase"), [[0,0,2]])

    def test_recolour_selected(self):
        self.assertEqual(apply_object_action([[1,0,2]], "leftmost", "recolour_3"), [[3,0,2]])

    def test_unselected_preserved(self):
        self.assertEqual(apply_object_action([[1,0,2]], "leftmost", "recolour_3"), [[3,0,2]])

    def test_audit(self):
        demos=[{"input":[[1,0,2]],"output":[[0,0,2]]}]
        self.assertTrue(audit_object_action("leftmost","erase",demos)["all_exact"])

    def test_search_ranked(self):
        demos=[{"input":[[1,0,2]],"output":[[0,0,2]]}]
        ranked=search_object_actions(demos)
        self.assertEqual(ranked[0]["rule"], "leftmost:erase")

    def test_invalid_action_and_selector(self):
        with self.assertRaises(ValueError): apply_object_action([[1]],"bad","erase")
        with self.assertRaises(ValueError): apply_object_action([[1]],"leftmost","bad")

    def test_empty_audit(self):
        with self.assertRaises(ValueError): audit_object_action("leftmost","erase",[])
        with self.assertRaises(ValueError): search_object_actions([])

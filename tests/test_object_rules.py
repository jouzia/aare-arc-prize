import unittest
from src.object_rules import SELECTORS, select_objects, apply_selector, audit_selector, search_selectors
from src.objects import extract_objects


class ObjectRuleTests(unittest.TestCase):
    def test_largest_selection(self):
        objects = extract_objects([[1, 1, 0, 2]])
        self.assertEqual(select_objects(objects, "largest"), [0])

    def test_ties_are_retained(self):
        objects = extract_objects([[1, 0, 2]])
        self.assertEqual(select_objects(objects, "largest"), [0, 1])

    def test_extreme_position(self):
        objects = extract_objects([[0, 2], [1, 0]])
        self.assertEqual(select_objects(objects, "topmost"), [0])

    def test_color_frequency_selector(self):
        objects = extract_objects([[1, 0, 1, 0, 2]])
        self.assertEqual(select_objects(objects, "most_common_colour"), [0, 1])

    def test_apply_selector_mask(self):
        self.assertEqual(apply_selector([[1, 0, 2]], "leftmost"), [[1, 0, 0]])

    def test_audit_and_search(self):
        demos = [{"input": [[1, 0, 2]], "output": [[1, 0, 0]]}]
        audit = audit_selector("leftmost", demos)
        self.assertTrue(audit["all_exact"])
        self.assertEqual(audit["evidence_status"], "hypothesis")
        results = search_selectors(demos)
        self.assertTrue(results[0]["all_exact"])

    def test_empty_and_invalid(self):
        with self.assertRaises(ValueError):
            audit_selector("largest", [])
        with self.assertRaises(ValueError):
            select_objects([], "not_a_rule")


if __name__ == "__main__":
    unittest.main()

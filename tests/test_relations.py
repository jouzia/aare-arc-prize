import unittest
from src.objects import extract_objects
from src.relations import pair_relations, describe_grid_relations


class RelationTests(unittest.TestCase):
    def test_direction_and_distance(self):
        objects = extract_objects([[1, 0, 2]])
        rel = pair_relations(objects)
        self.assertEqual(rel[0]["direction"], ["right"])
        self.assertEqual(rel[0]["cell_manhattan_distance"], 2)
        self.assertFalse(rel[0]["touching"])

    def test_touching(self):
        objects = extract_objects([[1, 2]])
        self.assertEqual(pair_relations(objects)[0]["cell_manhattan_distance"], 1)
        self.assertTrue(pair_relations(objects)[0]["touching"])

    def test_size_and_color_relations(self):
        objects = extract_objects([[1, 1, 0], [1, 2, 2]])
        rel = pair_relations(objects)
        self.assertEqual(rel[0]["size_relation"], "larger")
        self.assertFalse(rel[0]["same_colour"])

    def test_alignment_and_bbox_overlap(self):
        objects = extract_objects([[1, 0, 2], [1, 0, 2]])
        rel = pair_relations(objects)[0]
        self.assertTrue(rel["column_aligned"])
        self.assertFalse(rel["bbox_overlap"])

    def test_grid_summary(self):
        result = describe_grid_relations([[1, 0, 2]])
        self.assertEqual(result["object_count"], 2)
        self.assertEqual(len(result["relations"]), 2)

    def test_empty_and_validation(self):
        self.assertEqual(pair_relations([]), [])
        with self.assertRaises(ValueError):
            pair_relations("bad")


if __name__ == "__main__":
    unittest.main()

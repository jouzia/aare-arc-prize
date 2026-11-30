import unittest
from src.objects import extract_objects, object_mask


class ObjectTests(unittest.TestCase):
    def test_same_colour_four_connected_components(self):
        grid = [[1, 0, 1], [1, 0, 0], [0, 1, 1]]
        objects = extract_objects(grid)
        self.assertEqual([o["size"] for o in objects], [2, 1, 2])
        self.assertEqual(objects[0]["bbox"], (0, 0, 1, 0))
        self.assertEqual(objects[0]["grid"], [[1], [1]])

    def test_connectivity_eight(self):
        grid = [[1, 0], [0, 1]]
        self.assertEqual(len(extract_objects(grid, connectivity=4)), 2)
        self.assertEqual(len(extract_objects(grid, connectivity=8)), 1)

    def test_colors_are_separate_objects(self):
        self.assertEqual(len(extract_objects([[1, 2]])), 2)

    def test_custom_background(self):
        self.assertEqual(extract_objects([[0, 1]], background=1)[0]["colour"], 0)

    def test_mask(self):
        grid = [[1, 2], [3, 4]]
        self.assertEqual(object_mask(grid, [(0, 1), (1, 0)]), [[0, 2], [3, 0]])

    def test_invalid_connectivity_and_coordinates(self):
        with self.assertRaises(ValueError):
            extract_objects([[1]], connectivity=5)
        with self.assertRaises(ValueError):
            object_mask([[1]], [(2, 0)])


if __name__ == "__main__":
    unittest.main()

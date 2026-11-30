import unittest

from src.primitives import (
    crop_nonzero, flip_horizontal, flip_vertical, recolor,
    rotate_clockwise, rotate_counterclockwise, rotate_half_turn, translate,
)


class PrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.grid = [[1, 2, 3], [4, 5, 6]]

    def test_rotations(self):
        self.assertEqual(rotate_clockwise(self.grid), [[4, 1], [5, 2], [6, 3]])
        self.assertEqual(rotate_counterclockwise(self.grid), [[3, 6], [2, 5], [1, 4]])
        self.assertEqual(rotate_half_turn(self.grid), [[6, 5, 4], [3, 2, 1]])

    def test_flips(self):
        self.assertEqual(flip_horizontal(self.grid), [[3, 2, 1], [6, 5, 4]])
        self.assertEqual(flip_vertical(self.grid), [[4, 5, 6], [1, 2, 3]])

    def test_recolor_and_non_mutation(self):
        self.assertEqual(recolor(self.grid, {1: 9, 5: 0}), [[9, 2, 3], [4, 0, 6]])
        self.assertEqual(self.grid, [[1, 2, 3], [4, 5, 6]])

    def test_crop_nonzero(self):
        self.assertEqual(crop_nonzero([[0, 0, 0], [0, 2, 3], [0, 4, 0]]), [[2, 3], [4, 0]])
        self.assertEqual(crop_nonzero([[0, 0], [0, 0]]), [[0, 0], [0, 0]])

    def test_translate(self):
        self.assertEqual(translate([[1, 0], [0, 2]], 1, 0), [[0, 0], [1, 0]])
        self.assertEqual(translate([[1, 0], [0, 2]], -1, 0), [[0, 2], [0, 0]])

    def test_invalid_grid_and_mapping(self):
        with self.assertRaises(ValueError):
            rotate_clockwise([[1], [2, 3]])
        with self.assertRaises(ValueError):
            recolor(self.grid, {True: 3})


if __name__ == "__main__":
    unittest.main()

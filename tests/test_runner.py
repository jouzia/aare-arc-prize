import unittest
from src.runner import run_case

class IdentityStrategy:
    name="identity"
    def solve(self, grid):
        return [row[:] for row in grid]

class BadShapeStrategy:
    name="bad-shape"
    def solve(self, grid):
        return [[1]]

class RunnerTests(unittest.TestCase):
    def test_prediction_and_metrics(self):
        result=run_case(IdentityStrategy(), [[1,0],[0,1]], [[1,0],[0,1]])
        self.assertEqual(result["prediction"],[[1,0],[0,1]])
        self.assertTrue(result["evaluation"]["exact"])
    def test_without_target(self):
        result=run_case(IdentityStrategy(),[[1]])
        self.assertNotIn("evaluation",result)
    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            run_case(BadShapeStrategy(),[[1,2],[3,4]])

    def test_invalid_input_colour(self):
        with self.assertRaises(ValueError):
            run_case(IdentityStrategy(),[[10]])

if __name__=="__main__":
    unittest.main()

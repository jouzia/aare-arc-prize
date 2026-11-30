import unittest
from src.evaluator import evaluate

class EvaluatorTests(unittest.TestCase):
    def test_exact(self):
        self.assertTrue(evaluate([[1,2],[3,4]], [[1,2],[3,4]]).exact)
    def test_mismatch(self):
        result=evaluate([[1,0],[0,0]], [[1,0],[0,1]])
        self.assertEqual(result.mismatch_count,1)
        self.assertEqual(result.accuracy,0.75)
    def test_dimension_error(self):
        with self.assertRaises(ValueError):
            evaluate([[1]], [[1,2]])
    def test_ragged(self):
        with self.assertRaises(ValueError):
            evaluate([[1,2],[3]], [[1,2],[3,4]])

    def test_invalid_colour(self):
        with self.assertRaises(ValueError):
            evaluate([[10]], [[1]])

    def test_boolean_colour(self):
        with self.assertRaises(ValueError):
            evaluate([[True]], [[1]])

if __name__=="__main__":
    unittest.main()

import unittest
from strategies.identity import STRATEGY
from src.runner import run_case

class IdentityTests(unittest.TestCase):
    def test_identity(self):
        result=run_case(STRATEGY,[[0,1],[2,3]],[[0,1],[2,3]])
        self.assertTrue(result["evaluation"]["exact"])
    def test_copy(self):
        grid=[[1,2]]
        output=STRATEGY.solve(grid)
        output[0][0]=9
        self.assertEqual(grid,[[1,2]])

if __name__=="__main__":
    unittest.main()

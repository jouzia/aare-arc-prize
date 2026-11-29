import unittest
from src.experiment import ExperimentRecord

class ExperimentRecordTests(unittest.TestCase):
    def test_serializable_shape(self):
        record=ExperimentRecord("exp-001", ["abc"], "strategy", "test hypothesis")
        data=record.to_dict()
        self.assertEqual(data["split"], "training_demonstrations")
        self.assertEqual(data["evidence_status"], "hypothesis")
    def test_invalid_status(self):
        record=ExperimentRecord("exp-002", ["abc"], "strategy", "hypothesis", evidence_status="accepted")
        with self.assertRaises(ValueError):
            record.to_dict()
    def test_invalid_split(self):
        record=ExperimentRecord("exp-003", ["abc"], "strategy", "hypothesis", split="test")
        with self.assertRaises(ValueError):
            record.to_dict()

if __name__=="__main__":
    unittest.main()

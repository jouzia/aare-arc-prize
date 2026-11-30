import unittest, tempfile, json
from pathlib import Path
from src.task_io import load_task_json, task_pairs

class TaskIOTests(unittest.TestCase):
    def test_load(self):
        data={"train":[{"input":[[0]],"output":[[1]]}],"test":[{"input":[[2]]}]}
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",suffix=".json",delete=False) as f:
            json.dump(data,f); path=f.name
        try:
            task=load_task_json(path)
            train,test=task_pairs(task)
            self.assertEqual(train[0]["output"],[[1]])
            self.assertEqual(test[0]["input"],[[2]])
        finally:
            Path(path).unlink()

    def test_utf8_bom(self):
        data={"train":[{"input":[[0]],"output":[[1]]}],"test":[{"input":[[2]]}]}
        with tempfile.NamedTemporaryFile(mode="wb",suffix=".json",delete=False) as f:
            f.write(bytes.fromhex("efbbbf") + json.dumps(data).encode("utf-8")); path=f.name
        try:
            task=load_task_json(path)
            train,test=task_pairs(task)
            self.assertEqual(len(train),1)
            self.assertEqual(len(test),1)
        finally:
            Path(path).unlink()

    def test_invalid_colour(self):
        with self.assertRaises(ValueError):
            task_pairs({"train":[{"input":[[10]],"output":[[1]]}],"test":[]})
    def test_missing_train_output(self):
        with self.assertRaises(ValueError):
            task_pairs({"train":[{"input":[[0]]}],"test":[]})

if __name__=="__main__":
    unittest.main()

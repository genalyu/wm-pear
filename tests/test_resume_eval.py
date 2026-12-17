import io
import json
import unittest
from unittest.mock import Mock

from pear.models.n0.resume_eval import previous


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(suite="libero_goal", task=i, trial=0, split="test") for i in range(3)]
        self.seeds = [1217, 1221, 1225]
        self.row = dict(case=self.cases[2], version="frozen", elapsed=5.,
                        results=[dict(success=False, steps=300, sample_seed=1225)])

    def read(self, count=1):
        path = Mock()
        path.open.return_value = io.StringIO((json.dumps(self.row) + "\n") * count)
        return previous([path], self.cases, "frozen", self.seeds)

    def test_resume_does_not_reroll_failures(self):
        self.assertEqual(self.read(), {2: self.row})
        with self.assertRaises(ValueError):
            self.read(2)

    def test_reject_mixed(self):
        self.row["version"] = "stale"
        with self.assertRaises(ValueError):
            self.read()
        self.row["version"] = "frozen"
        self.row["results"][0]["sample_seed"] += 1
        with self.assertRaises(ValueError):
            self.read()
        self.row["results"][0]["sample_seed"] -= 1
        self.row["case"] = dict(self.cases[2], split="validation")
        with self.assertRaises(ValueError):
            self.read()

    def test_pure(self):
        case = dict(suite="robodojo", task="cover_blocks", layout_set=0, layout_id=0, split="test")
        row = dict(case=case, version="pure-pear", elapsed=15,
                   results=[dict(success=False, reason="invalid", seed=1217, steps=0)])
        path = Mock()
        path.open.return_value = io.StringIO(json.dumps(row))
        self.assertEqual(previous([path], [case], "pure-pear", [1217]), {0: row})
        row["results"][0]["reason"] = "simulator_crash"
        path.open.return_value = io.StringIO(json.dumps(row))
        with self.assertRaises(ValueError):
            previous([path], [case], "pure-pear", [1217])


if __name__ == "__main__":
    unittest.main()

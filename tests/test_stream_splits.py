import unittest

from pear.models.n0.unified_sft import REQUIRED
from pear.models.n0.stream_run import cases


class TestSplits(unittest.TestCase):
    def test_case_disjointness(self):
        layouts = {task: 55 for suite, task in REQUIRED if suite == "robodojo"}
        layouts.update({f"other{i}": 55 for i in range(52)})
        sets = {}
        for split in ("train", "validation", "test"):
            specs = list(cases(split, layouts, 1217))
            sets[split] = {(x["suite"], x["task"], x.get("trial"), x.get("layout_set"), x.get("layout_id"))
                           for x in specs}
            self.assertEqual(len(specs), len(sets[split]))
            self.assertEqual(len(specs), 132 if split == "train" else 368)
        self.assertEqual({x[:2] for x in sets["train"]}, REQUIRED)
        self.assertFalse(sets["test"] & sets["validation"])
        self.assertFalse(sets["train"] & (sets["test"] | sets["validation"]))


if __name__ == "__main__":
    unittest.main()

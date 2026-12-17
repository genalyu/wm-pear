import unittest
from pathlib import Path
import json
import torch
from torch import nn
from unittest.mock import patch

from pear.models.n0.episode_policy import Recorded
from pear.models.n0.unified_sft import dataset, REQUIRED, restore, save


class UnifiedTests(unittest.TestCase):
    def record(self):
        return dict(suite="libero_goal", task=0, source="demo_1", segment=4, chunk=16, video_stride=1, hz=20,
                    actions=[{}] * 3, frames=[dict(t=t) for t in range(12)], success=True)

    def test_truncation(self):
        from pear.models.n0.streaming import Cadence
        data = self.record()
        with patch.object(Path, "read_text", return_value=json.dumps(data)):
            record = Recorded.load("demo/episode.json")
        record.frame = lambda t: {"rgb": t}
        self.assertEqual([x["rgb"] for x in record.future(Cadence(), 0)], list(range(1, 9)))
        self.assertIsNone(record.future(Cadence(), 8))
        data["actions"].append({})
        with patch.object(Path, "read_text", return_value=json.dumps(data)), self.assertRaises(ValueError):
            Recorded.load("demo/episode.json")

    def test_coverage(self):
        self.assertEqual(len(REQUIRED), 132)
        data = self.record()
        with patch.object(Path, "rglob", return_value=[Path("demo/episode.json")]):
            with patch.object(Path, "read_text", return_value=json.dumps(data)):
                with self.assertRaisesRegex(ValueError, "Missing tasks"):
                    dataset("root")
                self.assertEqual(len(dataset("root", smoke=True)), 1)
            data["source"] = "demo_40"
            with patch.object(Path, "read_text", return_value=json.dumps(data)), self.assertRaises(ValueError):
                dataset("root", smoke=True)

    def test_checkpoint(self):
        model = nn.Sequential(nn.Linear(1, 1).requires_grad_(False), nn.Linear(1, 1))
        expected = model[1].weight.clone()
        with patch.object(Path, "mkdir"), patch.object(Path, "replace"), patch.object(torch, "save") as capture:
            save(model, "dummy.pt", stage="smoke")
        state = capture.call_args.args[0]
        self.assertEqual(set(state["params"]), {"1.weight", "1.bias"})
        state["params"] = {k: x.clone() for k, x in state["params"].items()}
        nn.init.zeros_(model[1].weight)
        with patch.object(torch, "load", return_value=state):
            self.assertEqual(restore(model, "dummy.pt"), {"stage": "smoke"})
        torch.testing.assert_close(model[1].weight, expected)


if __name__ == "__main__":
    unittest.main()

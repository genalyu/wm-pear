import random
import unittest
from types import SimpleNamespace

import torch

from pear.models.n0.start_chunks import clip, schedule, translation_loss


class StartTraining(unittest.TestCase):
    def test_time_alignment(self):
        row = dict(suite="libero_10", frames=[{"t": t, "rgb": [str(t)]} for t in range(37)],
                   steps=list(range(36)), actions=list(range(9)))
        cut, t = clip(row, None, random.Random(1))
        self.assertEqual(t, 16)
        self.assertEqual(cut["steps"], list(range(16, 32)))
        self.assertEqual(cut["actions"], [4, 5, 6, 7])
        self.assertEqual(cut["frames"][0], {"t": 0, "rgb": ["16"]})
        self.assertEqual(cut["frames"][-1], {"t": 16, "rgb": ["32"]})
        self.assertEqual(row["frames"][16]["t"], 16)
        with self.assertRaises(ValueError):
            clip(row, 1, random.Random(1))

    def test_memory_starts(self):
        tasks = {("robodojo", "cover_blocks"): ["x5"], ("libero_goal", 1): ["arm"]}
        order = [(p, i) for p, i, _ in schedule(tasks, 2, 7)]
        self.assertEqual(len(order), 6)
        self.assertEqual([i for p, i in order if p == "x5"], [0, 0])
        row = dict(suite="robodojo", frames=[{"t": i} for i in range(14)], actions=list(range(4)))
        start, tick = clip(row, 0, random.Random(0))
        self.assertEqual((tick, len(start["frames"])), (0, 14))
        with self.assertRaises(ValueError):
            clip(row, None, random.Random(0))

    def test_loss_preserves_stop(self):
        codec = SimpleNamespace(schema={"arm": ["x", "y"]}, field_sizes={("arm", "x"): 2, ("arm", "y"): 3})
        lp = torch.zeros(5, requires_grad=True)
        translation_loss(lp, codec, {"arm": {"x": .3, "y": 0.}}).backward()
        self.assertAlmostEqual(lp.grad[:2].sum().item(), -1.)
        self.assertAlmostEqual(lp.grad[2:].sum().item(), -.5)

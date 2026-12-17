import unittest
from types import SimpleNamespace

import torch

from pear.models.n0.motion_balance import action_loss, fit
from pear.models.n0.segment import ActionCodec


class MockTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class MotionTests(unittest.TestCase):
    def setUp(self):
        ctrl = SimpleNamespace(SCHEMA={"arm": ("x", "roll"), "gripper": ("width",)},
                               DECIMAL_N_BY_QUANTITY={"x": 1, "roll": 2, "width": 1})
        self.codec = ActionCodec(MockTokenizer(), ctrl)
        self.stop = dict(arm=dict(x=0., roll=0.), gripper=dict(width=0.))
        self.go = dict(arm=dict(x=-12.3, roll=.15), gripper=dict(width=-6.5))
        self.weights, self.audit = fit([[self.stop] * 20 + [self.go]])

    def test_movement_and_holds(self):
        for f in (("arm", "x"), ("arm", "roll"), ("gripper", "width")):
            self.assertGreater(self.weights[f, (1 if f[1] == "roll" else -1, True)],
                               self.weights[f, (0, False)])
            self.assertAlmostEqual(sum(r["weight"] * r["segments"] for r in self.audit if r["field"] == f), 21.)

    def test_reset_and_teacher(self):
        for action, prev in ((self.stop, None), (self.go, self.stop), (self.go, None)):
            _, _, decisions = self.codec.run(action)
            lp = torch.full((len(decisions),), -.5, requires_grad=True)
            loss = action_loss(lp, self.codec, action, prev, self.weights)
            loss.backward()
            self.assertTrue((lp.grad < 0).all())
            self.assertEqual(action_loss(lp, self.codec, action, prev, None).item(), .5)
            with self.assertRaises(ValueError):
                action_loss(lp[:-1], self.codec, action, prev, self.weights)


if __name__ == "__main__":
    unittest.main()

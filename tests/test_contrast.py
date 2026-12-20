"""Exercise the actual segment codec with a small deterministic tokenizer."""
import unittest
from types import SimpleNamespace

import torch

from pear.models.n0.segment import ActionCodec
from pear.models.n0.contrast import contrast_loss, rivals, reference_action


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(s) for s in text.replace(" -", "~")]

    def decode(self, ids):
        return "".join(map(chr, ids)).replace("~", " -")


class TestContrast(unittest.TestCase):
    def setUp(self):
        self.codec = ActionCodec(Tokenizer(), SimpleNamespace(
            SCHEMA={"arm": ("x", "y", "z", "yaw"), "gripper": ("width",)},
            DECIMAL_N_BY_QUANTITY=dict(x=1, y=1, z=1, yaw=2, width=1)))
        self.codec.begin_segment(True)

    def action(self, x, y=0., z=0., yaw=0., width=0.):
        return dict(arm=dict(x=x, y=y, z=z, yaw=yaw), gripper=dict(width=width))

    def test_hold(self):
        action = self.action(0., -.1, .1)
        _, _, ds = self.codec.run(action)
        self.assertEqual(list(rivals(self.codec, ds, action, action)), [])

    def test_correction(self):
        action = self.action(-.6, 12.3, 1., .05, 0.)
        last = self.action(.6, 1., 12., -.04, -1.)
        _, _, ds = self.codec.run(action)
        pairs = list(rivals(self.codec, ds, action, last))
        # A one-digit vs two-digit number diverges at the decimal decision.
        self.assertEqual(set(pairs), {(0, 32), (5, 46), (9, 50), (11, 126), (15, 126)})
        logits = torch.zeros(1, len(ds), 128, requires_grad=True)
        loss = contrast_loss(logits, ds, self.codec, action, last)
        loss.backward()
        for i, token in pairs:
            self.assertGreater(logits.grad[0, i, token].item(), 0.)
            self.assertLess(logits.grad[0, i, ds[i].choices[ds[i].selected]].item(), 0.)

    def test_matched_distribution(self):
        for n in (1, 4, 5, 103):
            xs = [self.action(i / 10.) for i in range(n)]
            refs = [reference_action(xs, i) for i in range(n)]
            self.assertCountEqual(xs, refs)
            for i, item in enumerate(xs):
                _, _, ds = self.codec.run(item)
                self.assertEqual(list(rivals(self.codec, ds, item, item, item)), [])
                self.assertEqual(len(list(rivals(self.codec, ds, item, None, refs[i]))), int(n > 1))

    def test_both_signs(self):
        for first in (False, True):
            self.codec.begin_segment(first)
            for number in (0., -0., .1, -.2, 1.9, -9., 10., -32.3, 99.9):
                action = self.action(number, -number, number, -.19, 2.)
                _, _, ds = self.codec.run(action)
                pairs = list(rivals(self.codec, ds, action, self.action(-number)))
                self.assertEqual(len(set(pairs)), len(pairs))
                for i, token in pairs:
                    self.assertIn(token, ds[i].choices)
                    self.assertNotEqual(token, ds[i].choices[ds[i].selected])


if __name__ == "__main__":
    unittest.main()

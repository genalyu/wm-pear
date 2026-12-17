import unittest
from types import SimpleNamespace

import torch

from pear.models.n0.stream_grpo import advantages, objective


class TestGroup(unittest.TestCase):
    def setUp(self):
        self.records = [SimpleNamespace(episode=dict(suite="libero_spatial", task=2, trial=4, seed=i,
                        instruction="task", split="train", policy_id="v1", temperature=1., success=bool(i),
                        old_logp=[[-1.]], actions=[{}])) for i in range(2)]

    def test_credit(self):
        a = advantages(self.records, "v1")
        torch.testing.assert_close(a, torch.tensor([-1., 1.]))
        lp = torch.tensor([-1.], requires_grad=True)
        objective(lp, lp.detach(), a[1], .2).backward()
        self.assertLess(lp.grad.item(), 0.)
        lp2 = torch.tensor([-.1], requires_grad=True)
        objective(lp2, torch.tensor([-1.]), a[1], .2).backward()
        self.assertEqual(lp2.grad.item(), 0.)
        self.records[1].episode["success"] = False
        self.assertFalse(advantages(self.records, "v1").any())

    def test_separation(self):
        for k, v in (("trial", 0), ("trial", 8), ("policy_id", "v0"), ("seed", 0), ("split", "test")):
            old = self.records[1].episode[k]
            self.records[1].episode[k] = v
            with self.assertRaises(ValueError):
                advantages(self.records, "v1")
            self.records[1].episode[k] = old


if __name__ == "__main__":
    unittest.main()

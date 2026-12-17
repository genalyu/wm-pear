import unittest

import torch

from pear.models.n0.streaming import append_suffix


class SuffixTest(unittest.TestCase):
    @torch.no_grad()
    def test_private_storage(self):
        prefix = torch.randn(1, 3, 2, 2)
        extra = torch.randn(1, 4, 2, 2)
        first = append_suffix(prefix, extra)
        second = append_suffix(first, extra)
        self.assertNotEqual(prefix.data_ptr(), first.data_ptr())
        self.assertEqual(second.data_ptr(), first.data_ptr())
        torch.testing.assert_close(second, torch.cat((prefix, extra, extra), dim=1))
        torch.testing.assert_close(first, second[:, :-4])
        larger = append_suffix(second, torch.ones(1, 300, 2, 2))
        self.assertNotEqual(larger.data_ptr(), second.data_ptr())
        torch.testing.assert_close(larger[:, :second.size(1)], second)

    def test_backprop(self):
        prefix = torch.randn(1, 7, 2, 2, requires_grad=True)
        extra = torch.randn(1, 1, 2, 2, requires_grad=True)
        append_suffix(prefix, extra).sum().backward()
        torch.testing.assert_close(extra.grad, torch.ones_like(extra))
        torch.testing.assert_close(prefix.grad, torch.ones_like(prefix))


if __name__ == "__main__":
    unittest.main()

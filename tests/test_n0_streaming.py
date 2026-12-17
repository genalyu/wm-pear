import unittest
from types import SimpleNamespace

import torch
from torch import nn

from pear.models.n0.streaming import Cadence, Event, Session, action_attention


class ToyWorld(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = {"video": True}
        self.vae = SimpleNamespace(config=SimpleNamespace(scale_factor_temporal=4))
        self.video_embed = nn.Linear(3, 4)
        self.attn = [None, None]
        self.nheads, self.head_dim = 2, 2
        self.policy_qkv = nn.ModuleList(nn.Linear(4, 12) for _ in self.attn)
        self.policy_out = nn.ModuleList(nn.Linear(4, 4) for _ in self.attn)

    def prepare(self, clip, latent_start, encoder_cache):
        z = torch.stack([item["rgb"].mean((2, 3)) for item in clip]).mean(0)
        return {"video": {"hidden": self.video_embed(z)}}

    def exchange(self, i, visible, state, data, *, history):
        video = state["video"]
        blank = visible.new_empty(1, 0, 2, 2)
        history.setdefault(i, (blank, blank))
        action_attention(self, i, video, history)
        return action_attention(self, i, visible, history)


class StreamTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.expert = SimpleNamespace(world=ToyWorld(), read=nn.Linear(4, 4), write=nn.Linear(4, 4))
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
        self.x = torch.randn(1, 20, 4, requires_grad=True)

    def events(self, n=4):
        return [Event(t, 1, n, [{"tick": i, "rgb": torch.ones(1, 2, 2, 2, 3) * i}
                                 for i in Cadence().observed(t)], 2 if not t else 0)
                for t in range(0, 20, 4) if t < 16]

    def run_layers(self, session, x, events, on_video=None):
        with session._layers(self.layers, events, on_video):
            for layer in self.layers:
                x = layer(x)
        return x

    def test_equivalence(self):
        calls = []
        batched = self.run_layers(Session(self.expert), self.x[:, :16], self.events(),
                                  lambda obs: calls.append(obs[0]))
        self.assertEqual(calls, [0, 8])
        live = Session(self.expert)
        ev = self.events(1)
        outputs = []
        for i in range(16):
            outputs.append(self.run_layers(live, self.x[:, i:i+1], [] if i % 4 else [ev[i//4]]))
        torch.testing.assert_close(torch.cat(outputs, 1), batched)
        self.assertEqual(live.kv[0][0].shape[1], 16 + 4 * 2)
        batched.sum().backward()
        self.assertGreater(self.expert.world.video_embed.weight.grad.abs().sum().item(), 0)

    def test_causal(self):
        base = self.run_layers(Session(self.expert), self.x[:, :16], self.events())
        changed = self.events()
        changed[1].frames[-1]["rgb"].add_(100)
        other = self.run_layers(Session(self.expert), self.x[:, :16], changed)
        torch.testing.assert_close(base[:, :4], other[:, :4])
        self.assertGreater((base[:, 4:] - other[:, 4:]).abs().sum().item(), 0)
        x = self.x[:, :16].detach().clone()
        x[:, 3].add_(1)
        altered = self.run_layers(Session(self.expert), x, self.events())
        torch.testing.assert_close(base[:, :3], altered[:, :3])

    def test_reject_future(self):
        events = self.events()
        events[1].frames[-1]["tick"] += 1
        with self.assertRaises(ValueError):
            self.run_layers(Session(self.expert), self.x[:, :16], events)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from pear.models.n0.episode_policy import EpisodePolicy, detach_history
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

    def test_sharded_head(self):
        def inner(input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=self.run_plain(input_ids), past_key_values=object())

        head = nn.Linear(4, 9)
        inner.language_model = SimpleNamespace(layers=self.layers)
        model = SimpleNamespace(model=inner, training=False, lm_head=head)
        ev = self.events(4)[0]
        rows = torch.tensor([1, 3])
        args = dict(input_ids=self.x[:, :4], image_grid_thw=torch.ones(2, 3))
        result = Session(self.expert).forward(model, dict(**args, logits_to_keep=rows), [ev])
        reference = Session(self.expert).forward(model, dict(**args, logits_to_keep=4), [ev])
        torch.testing.assert_close(result.logits, reference.logits[:, rows])

    def run_plain(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def test_reject_future(self):
        events = self.events()
        events[1].frames[-1]["tick"] += 1
        with self.assertRaises(ValueError):
            self.run_layers(Session(self.expert), self.x[:, :16], events)


class Tokenizer:
    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


class Processor:
    tokenizer = Tokenizer()

    def apply_chat_template(self, messages, **kwargs):
        return "sys<|im_start|>user\nimages<think>\n"

    def __call__(self, text, images, **kwargs):
        return dict(input_ids=torch.tensor([self.tokenizer.encode(text[0])]),
                    image_grid_thw=torch.ones(len(images), 3, dtype=torch.long))


class TestPolicy(unittest.TestCase):
    def test_segment_log_probs(self):
        torch.manual_seed(100)
        world = ToyWorld()
        forecasts = []

        def sample_flow(data, tasks, steps, return_clip):
            forecasts.append(data)
            return {"rgb": torch.zeros(1, 2, 8, 4, 4, 3)}

        world.sample_flow = sample_flow
        expert = SimpleNamespace(world=world, read=nn.Linear(4, 4), write=nn.Linear(4, 4))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(128, 4)
                self.output = nn.Linear(4, 128)
                self.stack = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
                self.model = SimpleNamespace(n0=expert, language_model=SimpleNamespace(layers=self.stack),
                                             get_rope_index=self.positions)

            def get_input_embeddings(self):
                return self.embedding

            def positions(self, input_ids, image_grid_thw):
                return torch.arange(input_ids.size(1)).view(1, 1, -1).expand(3, 1, -1), None

            def forward(self, input_ids, position_ids, past_key_values, use_cache, logits_to_keep, **kwargs):
                past = past_key_values or SimpleNamespace(length=0)
                assert past.length == int(position_ids.min())
                past.length += input_ids.size(1)
                h = self.embedding(input_ids)
                for layer in self.stack:
                    h = layer(h)
                keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
                return SimpleNamespace(logits=self.output(h[:, keep]), past_key_values=past)

        model = Model().eval()
        live, teacher = [EpisodePolicy(model, Processor(), "libero", "task") for _ in range(2)]
        clock = live.session.clock
        state = {part: dict.fromkeys(keys, 0.) for part, keys in live.transcript.codec.schema.items()}
        for tick in range(0, 20, 4):
            frames = [{"tick": t, "rgb": torch.ones(1, 2, 4, 4, 3) * t} for t in clock.observed(tick)]
            inp = state if clock.qwen(tick) else None
            act, likelihood, forecast = live.act(frames, inp, temperature=.7)
            expected, _ = teacher.replay(frames, inp, act, temperature=.7)
            torch.testing.assert_close(likelihood, expected)
            self.assertEqual(forecast is not None, clock.forecast(tick))
            self.assertEqual(live.position, teacher.position)
            expected.mean().backward()
            detach_history(teacher.session)
        self.assertEqual(len(forecasts), 3)


if __name__ == "__main__":
    unittest.main()

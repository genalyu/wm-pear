import unittest
from types import SimpleNamespace

import torch

from pear.models.n0.segment import ActionCodec, Transcript, family, score


class Letters:
    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


class CodecTest(unittest.TestCase):
    def test_sampling_and_replay(self):
        for name in ("libero", "robodojo"):
            ctrl, _, _, _ = family(name)
            codec = ActionCodec(Letters(), ctrl)
            data = {part: dict(zip(keys, [-12.3, -0., 0.4, 1.23, 0., -2.02]))
                    for part, keys in ctrl.SCHEMA.items()}
            action, ids, rows = codec.run(data)
            self.assertEqual(action, data)
            logged = []
            it = iter(rows)

            def sample(tokens, options):
                logged.extend(tokens)
                decision = next(it)
                self.assertEqual(decision.position, len(logged))
                self.assertEqual(decision.choices, options)
                return decision.selected

            live, emitted, replay = codec.run(sample=sample, finish=logged.extend)
            self.assertEqual(emitted, logged)
            self.assertEqual(replay, rows)
            self.assertEqual(codec.run(live)[1], ids)
            logits = torch.randn(1, len(rows), 128, requires_grad=True)
            expected = torch.stack([logits[0, i, list(d.choices)].log_softmax(-1)[d.selected]
                                    for i, d in enumerate(rows)])
            actual = score(logits, rows)
            torch.testing.assert_close(actual, expected)
            actual.mean().backward()
            self.assertTrue(logits.grad.isfinite().all())

    def test_no_stale_prompt(self):
        class Processor:
            tokenizer = Letters()

            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"] + "<|im_start|>user\n" + messages[1]["content"][0]["text"]

            def __call__(self, text, images, **kwargs):
                self.last = text[0]
                self.n = len(images)
                return {"input_ids": torch.tensor([self.tokenizer.encode(self.last)])}

        processor = Processor()
        script = Transcript(processor, "libero", "example instruction")
        state = {part: dict.fromkeys(keys, 0.) for part, keys in script.codec.schema.items()}
        for tick in range(0, 20, 4):
            frames = [{"tick": i, "rgb": torch.ones(1, 2, 8, 8, 3)} for i in script.clock.observed(tick)]
            at_start = tick % 16 == 0
            data, e, decisions = script.teacher(tick, frames, state if at_start else None, state)
            self.assertEqual((e.qwen_views, e.length), (2 if at_start else 0, data["input_ids"].size(1)))
            prefix = processor.tokenizer.decode(data["input_ids"][0, :e.prefix].tolist())
            self.assertEqual("example instruction" in prefix, tick == 0)
            if not at_start:
                self.assertEqual(prefix, ", ")
                with self.assertRaises(ValueError):
                    script.prefix(tick, frames, state)


if __name__ == "__main__":
    unittest.main()

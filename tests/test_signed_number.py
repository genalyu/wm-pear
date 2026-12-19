from types import SimpleNamespace
import unittest

from pear.models.n0.segment import ActionCodec


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [999] if text == " -" else list(map(ord, text))

    def decode(self, ids):
        return "".join(" -" if x == 999 else chr(x) for x in ids)


class SignCodec(unittest.TestCase):
    def test_signed_token_roundtrip(self):
        ctrl = SimpleNamespace(SCHEMA={"arm": ("x", "y", "z", "yaw")},
                               DECIMAL_N_BY_QUANTITY={"x": 1, "y": 1, "z": 1, "yaw": 2})
        codec = ActionCodec(Tokenizer(), ctrl)
        action = dict(arm=dict(x=-12.3, y=2.0, z=0., yaw=-.05))
        for joint in (False, True):
            codec.joint_sign = joint
            _, ids, target = codec.run(action)
            self.assertEqual(ids.count(999), 2 if joint else 0)
            expected = iter(target)
            seen = []

            def sample(block, choices):
                seen.extend(block)
                d = next(expected)
                self.assertEqual(d.position, len(seen))
                self.assertEqual(d.choices, choices)
                return d.selected

            parsed, actual, decisions = codec.run(sample=sample, finish=seen.extend)
            self.assertEqual(action, parsed)
            self.assertEqual(target, decisions)
            self.assertEqual(ids, actual)
            self.assertEqual(ids, seen)
            self.assertEqual(sum(codec.field_sizes.values()), len(decisions))
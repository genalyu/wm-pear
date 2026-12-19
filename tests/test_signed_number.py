from types import SimpleNamespace
import unittest

from pear.models.n0.segment import ActionCodec, verify_chunk


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text.replace(" -", chr(999)).replace(' [{"', chr(998)).replace("}},", chr(997))))

    def decode(self, ids):
        return "".join(map(chr, ids)).replace(chr(999), " -").replace(chr(998), ' [{"').replace(chr(997), "}},")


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

    def test_native_chunk(self):
        ctrl = SimpleNamespace(SCHEMA={"arm": ("x", "y", "z", "yaw"), "gripper": ("width",)},
                               DECIMAL_N_BY_QUANTITY={"x": 1, "y": 1, "z": 1, "yaw": 2, "width": 1})
        codec = ActionCodec(Tokenizer(), ctrl)
        actions = [dict(arm=dict(x=-10.2, y=float(i), z=.1, yaw=-.05), gripper=dict(width=0.)) for i in range(4)]
        verify_chunk(codec, actions)

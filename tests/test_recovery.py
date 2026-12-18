import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pear.models.n0.recovery import apply_starts, make_reset, reset_scene


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        out = io.BytesIO()
        np.savez(out, init=np.arange(16), original=np.arange(16))
        self.data = out.getvalue()
        self.row = dict(source="demo_2", suite="libero_goal", task=3, name="task", success=True,
                        frames=[{"state": i} for i in range(24)], actions=[{}] * 6,
                        steps=[[float(i)] * 7 for i in range(23)])
        self.case = dict(suite="libero_goal", task=3, split="train", trial=9)

    def test_prefix_replay(self):
        row = make_reset(self.row, self.data, remaining=2)
        self.assertEqual(len(row["controls"]), 16)
        self.assertNotIn("actions", row)
        self.assertEqual(row["state"], 16)
        dojo = dict(suite="robodojo", task="press_by_number", split="train")
        env = SimpleNamespace(_permissive_torch_load=contextlib.nullcontext,
                              _benchmark=lambda: SimpleNamespace(get_task_init_states=lambda t: np.zeros((50, 16))),
                              scene=SimpleNamespace(set_init_state=lambda x: 0, step=lambda u: (u[0] + 1, 0, False, {})))
        ctrl = SimpleNamespace(state=lambda scene, obs: obs)
        with patch.object(Path, "read_bytes", return_value=json.dumps(row).encode()):
            apply_starts([self.case, dojo], Path("starts"), 32)
            self.assertEqual(reset_scene(env, "starts/a", self.case, ctrl), 16)
            self.assertNotIn("train_limit", dojo)
            env.scene.step = lambda u: (0, 1, True, {})
            with self.assertRaisesRegex(ValueError, "terminal"):
                reset_scene(env, "starts/a", self.case, ctrl)
            self.case["split"] = "test"
            with self.assertRaises(ValueError):
                reset_scene(env, "starts/a", self.case, ctrl)

    def test_protect_scoring(self):
        with self.assertRaises(ValueError):
            apply_starts([dict(self.case, split="validation")], Path("root"), 32)
        for trial in (0, 11, 33, 40):
            with self.assertRaises(ValueError):
                make_reset(dict(self.row, source=f"demo_{trial}"), self.data, 4)


if __name__ == "__main__":
    unittest.main()

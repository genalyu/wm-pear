import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pear.envs.robodojo.stream_worker import run


class TestX5(unittest.TestCase):
    def test_reached_and_terminal(self):
        for pure, expected in ((False, [0, 4, 2]), (True, [0, 1, 1, 1, 1, 1, 1])):
            records = []
            n = 0

            def step(points):
                nonlocal n
                n += 1

            controller = SimpleNamespace(joint_targets={}, grip_commands={}, _step=step, _ended=lambda: n >= 6,
                                         state=lambda: {"t": n})
            controller.move = lambda action: controller._step({})
            obs = dict(vision={"head": dict(color=np.zeros((3, 3, 3), dtype=np.uint8))})
            scene = SimpleNamespace(unstable_envs=[], success=[True], get_obs_batch=lambda **kwargs: [obs])
            sim = SimpleNamespace(controller=controller, env=scene, _observe=lambda: obs, open=lambda: {"instruction": "x"},
                                  CAMERA_NAME_BY_KEY={"head": "head"}, CAMERAS=("head",), observation=obs,
                                  SCHEMA={"arm": ("x",)}, close=lambda: None)
            with patch("PIL.Image.Image.save"):
                run(sim, lambda: {"arm": {"x": 0}}, records.append, pure=pure)
            self.assertEqual([len(x["steps"]) for x in records], expected)
            self.assertEqual([x["success"] for x in records], [False] * (len(records) - 1) + [True])
            if not pure:
                self.assertEqual([f["t"] for record in records for f in record["frames"]], list(range(7)))


if __name__ == "__main__":
    unittest.main()

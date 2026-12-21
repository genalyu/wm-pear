import json
import math
import unittest
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

from pear.envs.libero import teacher_replay as replay


def pose(x=0., yaw=0.):
    return dict(x=x, y=0., z=0., roll=0., pitch=0., yaw=yaw)


class TeacherReplay(unittest.TestCase):
    def test_training_boundaries(self):
        state = dict(arm=pose(), gripper={"width": 0.})
        first = dict(instruction="move", suite="libero_10", task=1, trial=7, split="train",
                     steps=0, actions=[], executed=0, success=False, done=False, state=state)
        action = {"answer": "ignored</think>\n```json\n" + json.dumps(state) + "\n```"}
        last = dict(first, success=True, done=True, executed=1, steps=1, actions=[[0.] * 7])

        def parse(start=first, end=last, trial=7):
            return replay.parse(map(json.dumps, [start, action, end]), "libero_10", 1, trial)

        self.assertEqual(parse()[1][0][1], state)
        for trial in (0, 11, 33, 40):
            with self.assertRaisesRegex(ValueError, "Reserved"):
                parse(trial=trial)
        for field, value in (("success", False), ("steps", 2), ("task", 2), ("split", "test")):
            with self.assertRaises(ValueError):
                parse(end=dict(last, **{field: value}))

    def test_angles_and_precision(self):
        result = replay.difference(pose(4., -math.pi + .05), pose(2.21, math.pi - .05), -.94)
        self.assertEqual(result, dict(arm=pose(1.8, .1), gripper=dict(width=-.9)))

    def test_relative_commands_across_boundary(self):
        class FakeController:
            SCHEMA = replay.Controller.SCHEMA
            DECIMAL_N_BY_QUANTITY = replay.Controller.DECIMAL_N_BY_QUANTITY

            @staticmethod
            def _measured_quantities(scene, obs):
                return pose(obs)

            def __init__(self, scene, obs, action):
                self.observation = obs
                self.target = obs + action["arm"]["x"]

            def _arm_offsets(self):
                return np.array([min(1., self.target-self.observation), 0., 0., 0., 0., 0.])

            def _grip_direction(self):
                return 0.

            def _step_outcome(self):
                pass

        class Scene:
            x = 0.

            def step(self, u):
                self.x += u[0]
                return self.x, float(self.x == 7), self.x == 7, {}

        env = SimpleNamespace(scene=Scene(), _open_scene=lambda: 0., _no_render=nullcontext,
                              suite="libero_10", MAX_STEP_N_BY_SUITE={"libero_10": 520})
        with patch.object(replay, "Controller", FakeController):
            actions, steps = replay.search(env, [(pose(7.), 0.)] * 7, [], 0, 0)
        self.assertEqual([a["arm"]["x"] for a in actions], [7., 3.])
        self.assertEqual(len(steps), 7)


if __name__ == "__main__":
    unittest.main()

"""LIBERO streaming simulator. Run under the simulator python from a fresh episode directory."""

import json
import re
import sys

import numpy as np
from PIL import Image

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs.libero.env import LiberoEnv, MotionController


def run(suite, task, trial, receive, send, reset=None):
    # Demonstration conversion always constructed the environment with index zero
    # before replacing its simulator state. Match that bootstrap for recovery only.
    # No bootstrap frame or action reaches the policy or the return.
    env = LiberoEnv(suite, task, 0 if reset is not None else trial)
    limit = env.MAX_STEP_N_BY_SUITE[suite]
    tick = 0
    try:
        obs = env._open_scene()
        if reset is not None:
            from pear.models.n0.recovery import reset_scene
            path, case = reset
            if (case["suite"], case["task"], case["trial"]) != (suite, task, trial):
                raise ValueError("Wrong training reset")
            obs = reset_scene(env, path, case, MotionController)
            limit = min(limit, case["train_limit"])
        instruction = re.sub(r"\b(left|right)\b", lambda m: env.MIRRORED_SIDE_BY_SIDE[m.group(1)],
                             str(env._benchmark().get_task(task).language))

        def capture():
            paths = []
            for cam in env.CAMERAS:
                image = obs[env.OBSERVATION_KEY_BY_CAMERA[cam]][::-1, ::-1].copy()
                path = f"{tick}-{cam}.png"
                Image.fromarray(image).save(path, compress_level=1)
                paths.append(path)
            return dict(t=tick, state=MotionController.state(env.scene, obs), rgb=paths)

        send(dict(instruction=instruction, frames=[capture()], done=False, steps=[], success=False))
        while tick < limit:
            action = receive()
            JsonBlockProtocol.check_action(action, env.SCHEMA)
            control = MotionController(env.scene, obs, action)
            steps, frames = [], []
            for _ in range(min(4, limit - tick)):
                u = np.concatenate([control._arm_offsets(), [control._grip_direction()]])
                obs, reward, done, _ = env.scene.step(u)
                tick += 1
                control.observation = obs
                steps.append(u.tolist())
                frames.append(capture())
                if done or tick == limit:
                    break
                control._step_outcome()
            terminal = bool(done or tick == limit)
            send(dict(steps=steps, frames=frames, success=bool(done and reward > 0), done=terminal))
            if terminal:
                break
    finally:
        env._close_scene()


if __name__ == "__main__":
    if len(sys.argv) not in (4, 6):
        raise ValueError("Invalid simulator command")
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
        lambda: json.loads(input()), lambda result: print("OBS " + json.dumps(result), flush=True),
        reset=(sys.argv[4], json.loads(sys.argv[5])) if len(sys.argv) == 6 else None)

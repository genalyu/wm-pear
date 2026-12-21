"""Convert successful training-only PEAR rollouts to verified four-tick demonstrations."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

from pear.agent_loop.protocol import JsonBlockProtocol as Protocol
from .controller import MotionController as Controller


def parse(lines, suite, task, trial):
    if trial in (0, 11, 33, 40) or not 0 <= trial < 50:
        raise ValueError("Reserved or invalid initial state")
    rows = [json.loads(s) for s in lines]
    if len(rows) < 3 or len(rows) % 2 == 0:
        raise ValueError("Incomplete rollout")
    observations = rows[::2]
    instruction = observations[0]["instruction"]
    total = 0
    for i, obs in enumerate(observations):
        if (obs["split"], obs["suite"], obs["task"], obs["trial"], obs["instruction"]) != (
                "train", suite, task, trial, instruction):
            raise ValueError("Training source mismatch")
        n = obs["executed"]
        total += n
        final = i == len(observations) - 1
        if (n != len(obs["actions"]) or (n == 0) != (i == 0) or obs["steps"] != total
                or obs["done"] is not final or obs["success"] is not final):
            raise ValueError("Invalid step count or outcome")
        Protocol.check_action(obs["state"], Controller.SCHEMA)
    turns = []
    for start, answer, end in zip(observations, rows[1::2], observations[1:]):
        body = answer["answer"].rpartition("</think>")[2]
        matches = Protocol.JSON_BLOCK_PATTERN.findall(body)
        if not matches:
            raise ValueError("Missing teacher action")
        action = json.loads(matches[-1])
        Protocol.check_action(action, Controller.SCHEMA)
        turns.append((start, action, end))
    return instruction, turns


def difference(goal, actual, width):
    arm = {}
    for key in Controller.SCHEMA["arm"]:
        delta = goal[key] - actual[key]
        if key in ("roll", "pitch", "yaw"):
            delta = math.remainder(delta, 2 * math.pi)
        arm[key] = round(float(delta), Controller.DECIMAL_N_BY_QUANTITY[key]) + 0.
    return dict(arm=arm, gripper=dict(width=round(float(width), 1) + 0.))


def source_path(env, turns):
    obs = env._open_scene()
    path = [Controller._measured_quantities(env.scene, obs)]
    goals = []
    with env._no_render():
        for start, action, end in turns:
            if Controller.state(env.scene, obs) != start["state"]:
                raise ValueError("Teacher reset or replay divergence")
            target = {k: path[-1][k] + v for k, v in action["arm"].items()}
            for u in end["actions"]:
                goals.append((target, action["gripper"]["width"]))
                obs, reward, done, _ = env.scene.step(np.asarray(u))
                path.append(Controller._measured_quantities(env.scene, obs))
                if done and len(goals) != turns[-1][2]["steps"]:
                    raise ValueError("Premature termination in teacher replay")
            if Controller.state(env.scene, obs) != end["state"]:
                raise ValueError("Teacher end pose mismatch")
    if not done or reward <= 0:
        raise ValueError("Failed to reproduce recorded success")
    return goals, path


def search(env, goals, path, shift, lookahead):
    obs = env._open_scene()
    actions, steps = [], []
    # Favor the original PEAR target. If a target switch falls inside a segment,
    # try the other boundary or a short-horizon waypoint on the recorded path.
    with env._no_render():
        for t in range(0, len(goals), 4):
            goal, width = goals[min(t + shift, len(goals) - 1)]
            if lookahead:
                goal = path[min(t + lookahead, len(path) - 1)]
            action = difference(goal, Controller._measured_quantities(env.scene, obs), width)
            if any(abs(v) >= 100 for fields in action.values() for v in fields.values()):
                return None
            actions.append(action)
            control = Controller(env.scene, obs, action)
            for _ in range(min(4, env.MAX_STEP_N_BY_SUITE[env.suite] - t)):
                u = np.concatenate([control._arm_offsets(), [control._grip_direction()]])
                obs, reward, done, _ = env.scene.step(u)
                steps.append(u.tolist())
                if done:
                    return (actions, steps) if reward > 0 else None
                control.observation = obs
                control._step_outcome()
    return None


def verify(env, folder, actions, steps):
    obs = env._open_scene()
    frames = []
    for tick in range(len(steps) + 1):
        images = []
        for cam in env.CAMERAS:
            pix = obs[env.OBSERVATION_KEY_BY_CAMERA[cam]][::-1, ::-1].copy()
            if not np.isfinite(pix).all() or pix.std() <= 1:
                raise ValueError("Invalid camera frame")
            filename = f"{tick}-{cam}.jpg"
            Image.fromarray(pix).save(folder / filename, quality=95, subsampling=0)
            images.append(filename)
        frames.append(dict(t=tick, rgb=images, state=Controller.state(env.scene, obs)))
        if tick == len(steps):
            break
        if tick % 4 == 0:
            control = Controller(env.scene, obs, actions[tick // 4])
        u = np.concatenate([control._arm_offsets(), [control._grip_direction()]])
        if not np.allclose(u, steps[tick], atol=1e-6, rtol=0):
            raise ValueError("Rendered replay differs from controller")
        obs, reward, done, _ = env.scene.step(u)
        if bool(done) != (tick + 1 == len(steps)) or (done and reward <= 0):
            raise ValueError("Rendered replay failed")
        control.observation = obs
        if not done:
            control._step_outcome()
    return frames


def convert(log, destination, result):
    from .env import LiberoEnv

    suite, task, trial = result["suite"], result["task"], result["trial"]
    key = f"{suite}-{task}-{trial}"
    if result["success"] is not True or log.name != key + ".jsonl":
        raise ValueError("Expected successful training rollout")
    raw = log.read_bytes()
    instruction, turns = parse(raw.decode().splitlines(), suite, task, trial)
    env = LiberoEnv(suite, task, trial)
    try:
        goals, path = source_path(env, turns)
        if len(goals) != result["steps"] or len(goals) > env.MAX_STEP_N_BY_SUITE[suite]:
            raise ValueError("Unexpected trajectory length")
        for shift, lookahead in ((1, 0), (0, 0), (2, 0), (3, 0), (1, 5), (1, 4), (2, 6)):
            candidate = search(env, goals, path, shift, lookahead)
            if candidate is None:
                continue
            actions, steps = candidate
            with tempfile.TemporaryDirectory(dir=destination) as tmp:
                folder = Path(tmp) / key
                folder.mkdir()
                frames = verify(env, folder, actions, steps)
                row = dict(suite=suite, task=task, split="train", source=f"pear_{trial}",
                           source_sha256=hashlib.sha256(raw).hexdigest(), instruction=instruction,
                           provenance="mit-han-lab/Qwen3.8-27B-PEAR", success=True, steps=steps,
                           frames=frames, actions=actions, hz=20, chunk=16, segment=4, video_stride=1,
                           conversion=dict(target_offset=shift, waypoint=lookahead))
                (folder / "episode.json").write_text(json.dumps(row, allow_nan=False))
                if (destination / key).exists():
                    raise FileExistsError(key)
                shutil.move(str(folder), destination / key)
            return dict(verified=True, turns=len(turns), segments=len(actions), steps=len(steps),
                        conversion=row["conversion"])
        return dict(verified=False, turns=len(turns), reason="no_successful_conversion")
    finally:
        env._close_scene()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    info = json.loads(args.summary.read_text())
    src = args.summary.parent / f"{info['suite']}-{info['task']}-{info['trial']}.jsonl"
    args.destination.mkdir(exist_ok=True, parents=True)
    print(json.dumps(convert(src, args.destination, info)), flush=True)

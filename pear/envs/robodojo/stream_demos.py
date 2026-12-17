"""Convert the official RoboDojo X5 training split to the PEAR controller coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pear.envs.robodojo.controller import MotionController as C


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
TASKS = ("press_by_number", "cover_blocks")


def quantities(group, t):
    poses, fingers = {}, {}
    for arm in C.ARMS:
        pose = np.asarray(group[arm + "_ee_poses"][t], dtype=np.float64)
        g = float(group[arm + "_ee_joint_states"][t, 0])
        if not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-3 or not -.05 <= g <= 1.05:
            raise ValueError("Invalid X5 tool pose or opening")
        poses[arm] = C.tool_pose_of_link(pose)
        # X5 robot_config.yml gripper_scale in metres per finger.
        fingers[arm] = [-.01 + .054 * float(np.clip(g, 0, 1))] * 2
    return C.quantities(poses, fingers)


def segment(state, target):
    delta = {}
    for part, keys in C.SCHEMA.items():
        delta[part] = {}
        for key in keys:
            value = target[part][key] - state[part][key]
            if key in ("roll", "pitch", "yaw"):
                value = (value + np.pi) % (2 * np.pi) - np.pi
            delta[part][key] = float(value)
    return C.state_of_quantities(delta)


def labels(source):
    if int(source["additional_info/frequency"][()]) != 25:
        raise ValueError("Expected 25 Hz X5 trajectories")
    n = len(source["state/left_ee_poses"])
    if n < 17 or any(len(source["vision"][cam]["colors"]) != n for cam in CAMERAS):
        raise ValueError("Incomplete camera streams")
    if source.attrs.get("fix_obs_shift_rgb") != "shift_drop_first_drop_last+rgb_jpeg":
        raise ValueError("Check frame alignment before using this version")
    arrays = {name: {k: v[:] for k, v in source[name].items() if k.endswith(("_ee_poses", "_ee_joint_states"))}
              for name in ("state", "action")}
    states = [quantities(arrays["state"], i) for i in range(n)]
    # No last action without a following observation. The final partial segment is retained.
    actions = [segment(states[t], quantities(arrays["action"], min(t + 4, n - 1) - 1))
               for t in range(0, n - 1, 4)]
    return list(map(C.state_of_quantities, states)), actions


def convert(path, manifest, out):
    import h5py

    task = path.parents[2].name
    if task not in TASKS:
        raise ValueError(task)
    key = f"data/RoboDojo/{task}/arx_x5/data/{path.name}"
    size, expected = manifest[key]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if path.stat().st_size != size or digest != expected:
        raise ValueError(f"Unexpected file {key}")
    root = out / task / path.stem
    root.mkdir(parents=True, exist_ok=False)
    with h5py.File(path, "r") as f:
        states, actions = labels(f)
        frames = []
        for t, state in enumerate(states):
            paths = []
            for cam in CAMERAS:
                raw = bytes(f["vision"][cam]["colors"][t])
                if not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
                    raise ValueError("Incomplete JPEG image")
                name = f"{t}-{cam}.jpg"
                (root / name).write_bytes(raw)
                paths.append(name)
            frames.append(dict(t=t, state=state, rgb=paths))
        record = dict(suite="robodojo", task=task, split="train", source=key, source_sha256=digest,
                      instruction=f["instruction"][()].decode(), actions=actions, frames=frames,
                      hz=25, segment=4, chunk=16, video_stride=1, success=None,
                      provenance="RoboDojo-Benchmark/RoboDojo")
    (root / "episode.json").write_text(json.dumps(record, allow_nan=False))
    print(task, path.name, len(frames), len(actions), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    files = json.loads(args.manifest.read_text())
    for key in sorted(files):
        if key.startswith("data/RoboDojo/") and key.endswith(".hdf5"):
            if ".." in Path(key).parts:
                raise ValueError(key)
            convert(args.root / key, files, args.out)

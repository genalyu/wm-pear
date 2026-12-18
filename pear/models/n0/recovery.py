"""Construct training-only LIBERO resets from verified controller replay, with no future labels."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np


HELD_OUT = (0, 11, 33, 40)


def make_reset(row, archive, remaining):
    demo = int(row["source"].split("_")[-1])
    n = len(row["steps"])
    if (remaining < 1 or row["success"] is not True or not 0 <= demo < 50 or demo in HELD_OUT
            or n < 1 or len(row["frames"]) != n + 1 or len(row["actions"]) != (n + 3) // 4):
        raise ValueError("Invalid demonstration")
    index = max(0, ((n + 3) // 4 - remaining) * 4)
    controls = np.asarray(row["steps"][:index], dtype=np.float64).reshape(index, 7)
    if not np.isfinite(controls).all():
        raise ValueError("Invalid controller prefix")
    with np.load(io.BytesIO(archive), allow_pickle=False) as data:
        states = {key: data[key].tolist() for key in ("init", "original")}
    return dict(suite=row["suite"], task=row["task"], demo=demo, name=row["name"],
                controls=controls.tolist(), state=row["frames"][index]["state"], **states)


def build(raw, rgb, supplement, out, remaining):
    from .unified_sft import SUITES

    out.mkdir(exist_ok=False, parents=True)
    for suite, count in SUITES.items():
        with tarfile.open(raw / f"{suite}.tar") as source:
            names = {m.name.lstrip("./"): m for m in source.getmembers() if m.isfile()}
            for task in range(count):
                folder = supplement if (suite, task) == ("libero_90", 51) else rgb
                stem = f"{suite}-{task:02d}"
                with tarfile.open(folder / f"{stem}.tar") as bundle:
                    records = sorted(m.name for m in bundle.getmembers() if m.isfile() and m.name.endswith("/episode.json"))
                    row = json.load(bundle.extractfile(records[0]))
                if (row["suite"], row["task"]) != (suite, task):
                    raise ValueError(f"Wrong data source for {stem}")
                key = f'{suite}/{row["name"]}_demo/{row["source"]}.npz'
                reset = make_reset(row, source.extractfile(names[key]).read(), remaining)
                path = out / f"{stem}.json"
                path.write_text(json.dumps(reset, allow_nan=False))
                print(stem, reset["demo"], len(reset["controls"]), flush=True)


def apply_starts(queue, directory, limit):
    if any(c["split"] != "train" for c in queue) or limit < 4 or limit % 4:
        raise ValueError("Recovery starts are exclusive to GRPO training")
    for case in queue:
        if case["suite"] == "robodojo":
            continue
        path = directory / f'{case["suite"]}-{case["task"]:02d}.json'
        blob = path.read_bytes()
        row = json.loads(blob)
        if (row["suite"], row["task"]) != (case["suite"], case["task"]) or row["demo"] in HELD_OUT:
            raise ValueError("Mismatched or held-out demonstration")
        case.update(trial=row["demo"], reset_sha256=hashlib.sha256(blob).hexdigest(), train_limit=limit)


def reset_scene(env, path, case, controller):
    blob = Path(path).read_bytes()
    if (case["split"] != "train" or case["trial"] in HELD_OUT
            or case["reset_sha256"] != hashlib.sha256(blob).hexdigest()):
        raise ValueError("Invalid training reset")
    row = json.loads(blob)
    if (row["suite"], row["task"], row["demo"]) != (case["suite"], case["task"], case["trial"]):
        raise ValueError("Incorrect controller record")
    with env._permissive_torch_load():
        starts = env._benchmark().get_task_init_states(case["task"])
    for key in ("init", "original"):
        state = np.asarray(row[key])
        if any(state.shape == np.shape(starts[i]) and
               np.allclose(state[10:], np.asarray(starts[i])[10:], atol=1e-5) for i in HELD_OUT):
            raise ValueError("Evaluation state leakage")
    obs = env.scene.set_init_state(np.asarray(row["init"]))
    for u in row["controls"]:
        obs, _, done, _ = env.scene.step(np.asarray(u))
        if done:
            raise ValueError("Demonstration prefix reached terminal before the policy")
    actual = controller.state(env.scene, obs)
    if actual != row["state"]:
        raise ValueError(f"Reset mismatch for {case}: expected {row['state']}, measured {actual}")
    return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "rgb", "supplement", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--remaining", type=int, required=True)
    build(**vars(parser.parse_args()))

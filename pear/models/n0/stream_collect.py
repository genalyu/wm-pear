"""One policy for both simulator backends. Keep all sampled probabilities with the rollout."""

import json
from pathlib import Path
import subprocess

import torch

from .episode_policy import EpisodePolicy, Recorded


def collect(model, processor, directory, command, case, *, policy_id, seed, temperature, flow_steps=2):
    """Run an episode to a simulator terminal state. A failed worker is never a negative reward."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    family = "robodojo" if case["suite"] == "robodojo" else "libero"
    episode = dict(**case, hz=25 if family == "robodojo" else 20, chunk=16, segment=4, video_stride=1,
                   policy_id=policy_id, temperature=temperature, seed=seed, source=directory.name,
                   actions=[], steps=[], frames=[], old_logp=[])
    record = Recorded(directory, episode)
    policy = None
    generator = None
    with (directory / "simulator.log").open("w") as log, subprocess.Popen(
        command, cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True
    ) as worker:
        try:
            for line in worker.stdout:
                if not line.startswith("OBS "):
                    print(line, file=log, end="")
                    continue
                response = json.loads(line[4:])
                frames = response["frames"]
                count = len(episode["frames"])
                expected = len(response["steps"]) if count else 1
                if (not 1 <= expected <= 4 or (count and not response["done"] and expected != 4)
                        or [f["t"] for f in frames] != list(range(count, count + expected))):
                    raise RuntimeError("Incomplete sensor clock")
                episode["frames"].extend(frames)
                episode["steps"].extend(response["steps"])
                if response["done"]:
                    episode["success"] = response["success"]
                    break
                if policy is None:
                    episode["instruction"] = response["instruction"]
                    policy = EpisodePolicy(model, processor, family, episode["instruction"])
                    generator = torch.Generator(device=policy.device).manual_seed(seed)
                tick = policy.session.tick
                if tick != len(episode["steps"]):
                    raise ValueError("Unaligned simulation")
                obs, state = record.observation(policy.session.clock, tick)
                act, lp, video = policy.act(obs, state, temperature=temperature, generator=generator,
                                            flow_steps=flow_steps)
                if not torch.isfinite(lp).all() or (video is not None and not torch.isfinite(video).all()):
                    raise FloatingPointError("Nonfinite model output")
                episode["actions"].append(act)
                episode["old_logp"].append(lp.tolist())
                print(json.dumps(act, allow_nan=False), file=worker.stdin, flush=True)
            worker.stdin.close()
            for line in worker.stdout:
                print(line, file=log, end="")
            if worker.wait() or "success" not in episode or not episode["actions"]:
                raise RuntimeError(f"Simulator did not complete: {directory}")
        finally:
            if worker.poll() is None:
                worker.terminate()
    path = directory / "episode.json"
    path.write_text(json.dumps(episode, allow_nan=False))
    return Recorded.load(path)

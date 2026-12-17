"""Launch versioned group rollouts or paired held-out evaluation using one unified policy."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from .stream_collect import collect
from .stream_grpo import update
from .unified_sft import REQUIRED, SUITES, adapters, load_policy, save


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cases(split, layout_counts, seed):
    """All supported LIBERO suites and the official X5 layout roster. Never tune on test initial states."""
    if len(layout_counts) != 54 or min(layout_counts.values()) < 4:
        raise ValueError("Expected the full RoboDojo layout-set 0 roster")
    rng = random.Random(seed)
    for suite, count in SUITES.items():
        for task in range(count):
            trials = {"test": (0, 40), "validation": (11, 33)}.get(split)
            if split == "train":
                trials = [rng.choice([k for k in range(50) if k not in (0, 11, 33, 40)])]
            for trial in trials:
                yield dict(suite=suite, task=task, trial=trial, split=split)
    for task, count in sorted(layout_counts.items()):
        if split == "train" and ("robodojo", task) not in REQUIRED:
            continue
        if split == "train":
            # Separate training layouts from the evaluation set.
            layout_set, layouts = 1, [rng.randrange(min(count, 10))]
        elif split == "validation":
            layout_set, layouts = 0, (2, 3)
        else:
            layout_set, layouts = 0, (0, 1)
        for layout in layouts:
            yield dict(suite="robodojo", task=task, layout_set=layout_set, layout_id=layout,
                       config_name="arx_x5", random_seed=7, split=split)


def sim_command(case, libero, dojo):
    if case["suite"] == "robodojo":
        if not dojo:
            raise ValueError("A RoboDojo simulator launcher is required")
        return [str(dojo.resolve()), json.dumps(case)]
    return [str(libero.resolve()), "-m", "pear.envs.libero.stream_worker",
            case["suite"], str(case["task"]), str(case["trial"])]


def check_stage(path, split):
    state = torch.load(path, map_location="meta", weights_only=True)
    meta = state["meta"]
    if not meta.get("stage", "").startswith(("sft-", "grpo-")) or set(map(tuple, meta["tasks"])) != REQUIRED:
        raise ValueError("Expected a unified policy trained on every task")
    if split == "test" and (not meta["stage"].startswith("grpo-") or meta.get("updates", 0) < 1
                            or set(map(tuple, meta["sampled"])) != REQUIRED):
        raise ValueError("Final evaluation requires complete GRPO sampling and at least one actual update")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "video", "checkpoint", "layouts", "libero", "dojo", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--split", choices=("train", "validation", "test"), required=True)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--temperature", type=float, default=.8)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--validation-cases", type=int, nargs="+", help="Indices in the validation roster")
    args = p.parse_args()
    training = args.split == "train"
    if not 0 <= args.shard < args.shards or training and args.shards != 1:
        p.error("Only immutable evaluation checkpoints can be split across independent jobs")
    if args.group_size < 2 or args.temperature <= 0 or args.lr <= 0:
        p.error("Invalid GRPO settings")
    meta = check_stage(args.checkpoint, args.split)
    manifest = json.loads(args.layouts.read_text())
    queue = list(cases(args.split, manifest, args.seed))
    if args.validation_cases is not None:
        ids = args.validation_cases
        if args.split != "validation" or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(queue):
            p.error("Invalid validation subset")
        queue = [queue[i] for i in ids]
    if training:
        random.Random(args.seed).shuffle(queue)
    queue = queue[args.shard::args.shards]
    if not queue:
        p.error("Empty work shard")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.enabled = False
    torch.manual_seed(args.seed)
    version = digest(args.checkpoint)
    start_version = version
    print("queue", len(queue), "policy", version, flush=True)
    model, processor = load_policy(args.model, args.video, init=args.checkpoint)
    optimizer = torch.optim.AdamW(adapters(model).values(), lr=args.lr, foreach=False) if training else None
    sampled = set()
    updates = meta.get("updates", 0)
    with (args.out / "results.jsonl").open("x") as log:
        for index, case in enumerate(queue):
            start = time.monotonic()
            command = sim_command(case, args.libero, args.dojo)
            group, results = [], []
            for member in range(args.group_size if training else 1):
                global_index = args.shard + index * args.shards
                seed = args.seed + global_index * args.group_size + member
                folder = args.out / f"case-{global_index}-{member}"
                print("start", global_index, member, case, flush=True)
                record = collect(model, processor, folder, command, case, policy_id=version, seed=seed,
                                 temperature=args.temperature if training else 0.)
                d = record.episode
                results.append(dict(sample_seed=seed, success=d["success"], steps=len(d["steps"])))
                group.append(record)
            before = version
            stats = {}
            if training:
                stats = update(model, processor, optimizer, [group], version)
                sampled.add((case["suite"], case["task"]))
                if stats["updated"]:
                    updates += 1
                    path = args.out / "grpo.pt"
                    save(model, path, stage=f"grpo-{updates}", parent=before, initial=start_version,
                         tasks=sorted(REQUIRED), sampled=sorted(sampled), updates=updates, seed=args.seed)
                    version = digest(path)
            for record in group:
                # Only discard transient simulator RGBs in this new rollout after replay.
                # Keep the complete action/state trace, old log probabilities and simulator log.
                for frame in record.root.glob("*.png"):
                    frame.unlink()
            row = dict(case=case, version=before, elapsed=time.monotonic() - start, results=results, **stats)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
    if training:
        if sampled != REQUIRED or updates <= meta.get("updates", 0):
            raise RuntimeError("Incomplete training or all outcome groups were constant")
        save(model, args.out / "final.pt", stage=f"grpo-{updates}", initial=start_version,
             tasks=sorted(REQUIRED), sampled=sorted(sampled), updates=updates, seed=args.seed)
    (args.out / "COMPLETE").touch()


if __name__ == "__main__":
    main()

"""Launch versioned group rollouts or paired held-out evaluation using one unified policy."""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from .resume_eval import previous
from .replicas import digest, samplers, run_group
from .stream_grpo import update
from .unified_sft import REQUIRED, SUITES, adapters, load_policy, save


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


def sim_command(case, libero, dojo, starts=None):
    if case["suite"] == "robodojo":
        if not dojo:
            raise ValueError("A RoboDojo simulator launcher is required")
        return [str(dojo.resolve()), json.dumps(case)]
    command = [str(libero.resolve()), "-m", "pear.envs.libero.stream_worker",
               case["suite"], str(case["task"]), str(case["trial"])]
    if "reset_sha256" in case:
        if case["split"] != "train" or not starts:
            raise ValueError("No demonstration starts for evaluation")
        path = starts / f'{case["suite"]}-{case["task"]:02d}.json'
        command.extend([str(path.resolve()), json.dumps(case)])
    return command


def check_stage(path, split):
    state = torch.load(path, map_location="meta", weights_only=True)
    meta = state["meta"]
    if not meta.get("stage", "").startswith(("sft-", "grpo-")) or set(map(tuple, meta["tasks"])) != REQUIRED:
        raise ValueError("Expected a unified policy trained on every task")
    if split == "test" and (meta.get("recovery") or not meta["stage"].startswith("grpo-") or meta.get("updates", 0) < 1
                            or set(map(tuple, meta["sampled"])) != REQUIRED):
        raise ValueError("Final evaluation requires complete GRPO sampling and at least one actual update")
    return meta


def schedule(args):
    return {key: getattr(args, key) for key in ("seed", "group_size", "temperature", "lr")}


def resume_meta(args, queue):
    meta = torch.load(args.resume, map_location="cpu", weights_only=True)["meta"]
    if (meta["stage"] != "sampling" or meta["initial"] != digest(args.checkpoint)
            or meta["schedule"] != schedule(args) or meta["queue"] != queue
            or not 0 < meta["index"] <= len(queue) or "optimizer" not in meta):
        raise ValueError("Invalid GRPO resume point")
    prefix = {(c["suite"], c["task"]) for c in queue[:meta["index"]]}
    if set(map(tuple, meta["sampled"])) != prefix:
        raise ValueError("GRPO coverage does not match the completed prefix")
    return meta


def motion_summary(actions):
    if not actions:
        raise ValueError("Missing action sequence")
    moving = sum(any(abs(values[k]) >= .2 for part, values in a.items() if part.endswith("arm")
                     for k in ("x", "y", "z")) for a in actions)
    return dict(segments=len(actions), moving=moving,
                unique=len({json.dumps(a, sort_keys=True, allow_nan=False) for a in actions}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "video", "checkpoint", "layouts", "libero", "dojo", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--split", choices=("train", "validation", "test"), required=True)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--temperature", type=float, default=.8)
    p.add_argument("--sample-validation", action="store_true",
                   help="Diagnose the GRPO behavior distribution on frozen validation cases")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--validation-cases", type=int, nargs="+", help="Indices in the validation roster")
    p.add_argument("--replicas", type=int, default=1, help="Concurrent sampling copies for a single GRPO group")
    p.add_argument("--resume", type=Path, help="Continue GRPO with its optimizer and immutable task order")
    p.add_argument("--reuse-complete", action="store_true",
                   help="Check the resume directory for already finished on-policy training members")
    p.add_argument("--starts", type=Path, help="Verified LIBERO controller prefixes for recovery GRPO only")
    p.add_argument("--train-limit", type=int, default=48, help="Native steps after a recovery reset")
    p.add_argument("--prior", type=Path, nargs="+", default=[], help="Read-only previous evaluation results.jsonl")
    args = p.parse_args()
    training = args.split == "train"
    if args.reuse_complete and (not training or not args.resume):
        p.error("Reusing training members requires a matching GRPO resume point")
    if args.sample_validation and (args.split != "validation" or args.prior):
        p.error("Stochastic validation requires new, non-test episodes")
    if not 0 <= args.shard < args.shards or training and args.shards != 1:
        p.error("Only immutable evaluation checkpoints can be split across independent jobs")
    if args.group_size < 2 or args.temperature <= 0 or args.lr <= 0:
        p.error("Invalid GRPO settings")
    if not 1 <= args.replicas <= (args.group_size if training else 1):
        p.error("Use replicas only within one training group")
    meta = check_stage(args.checkpoint, args.split)
    manifest = json.loads(args.layouts.read_text())
    queue = list(cases(args.split, manifest, args.seed))
    if args.validation_cases is not None:
        ids = args.validation_cases
        if args.split != "validation" or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(queue):
            p.error("Invalid validation subset")
        queue = [queue[i] for i in ids]
    if args.starts:
        from .recovery import apply_starts
        apply_starts(queue, args.starts, args.train_limit)
    if training:
        random.Random(args.seed).shuffle(queue)
    if training and args.prior:
        p.error("GRPO must use --resume with optimizer state")
    done = {}
    if args.prior:
        seeds = [args.seed + i * args.group_size for i in range(len(queue))]
        done = previous(args.prior, queue, digest(args.checkpoint), seeds)
    queue = queue[args.shard::args.shards]
    if not queue:
        p.error("Empty work shard")
    if args.resume:
        if not training:
            p.error("Resume is only supported for GRPO")
        meta = resume_meta(args, queue)
        args.checkpoint = args.resume
    args.out.mkdir(parents=True, exist_ok=False)
    with samplers(args) as (main_sampler, pools):
        run(args, meta, queue, main_sampler, pools, done)


def run(args, meta, queue, main_sampler, pools, done):
    training = args.split == "train"
    checkpoint = args.checkpoint
    version = start_version = main_sampler.version
    print("queue", len(queue), "policy", version, flush=True)
    model, processor = main_sampler.model, main_sampler.processor
    optimizer = torch.optim.AdamW(adapters(model).values(), lr=args.lr, foreach=False) if training else None
    sampled = set()
    updates = meta.get("updates", 0)
    offset = 0
    prior_updates = updates
    if args.resume:
        optimizer.load_state_dict(meta.pop("optimizer"))
        sampled = set(map(tuple, meta["sampled"]))
        offset = meta["index"]
        start_version = meta["initial"]
        prior_updates = meta["prior_updates"]
    with (args.out / "results.jsonl").open("x") as log:
        for index, case in enumerate(queue[offset:], offset):
            global_index = args.shard + index * args.shards
            if global_index in done:
                if done[global_index]["version"] != version:
                    raise RuntimeError("Evaluation policy changed after reading previous logs")
                print(json.dumps(done[global_index]), file=log, flush=True)
                continue
            start = time.monotonic()
            command = sim_command(case, args.libero, args.dojo, args.starts)
            requests, results = [], []
            for member in range(args.group_size if training else 1):
                seed = args.seed + global_index * args.group_size + member
                folder = args.out / f"case-{global_index}-{member}"
                print("start", global_index, member, case, flush=True)
                requests.append(dict(directory=folder, command=command, case=case, policy_id=version, seed=seed,
                                     temperature=args.temperature if training or args.sample_validation else 0.))
            previous_root = args.resume.parent if args.reuse_complete else None
            group = run_group(main_sampler, pools, checkpoint, requests, previous=previous_root)
            for record in group:
                d = record.episode
                results.append(dict(sample_seed=d["seed"], success=d["success"], steps=len(d["steps"]),
                                    temperature=d["temperature"], **motion_summary(d["actions"])))
            before = version
            stats = {}
            if training:
                stats = update(model, processor, optimizer, [group], version)
                sampled.add((case["suite"], case["task"]))
                if stats["updated"]:
                    updates += 1
                if stats["updated"] or (index + 1) % 4 == 0 or index + 1 == len(queue):
                    checkpoint = args.out / "progress.pt"
                    save(model, checkpoint, stage="sampling", parent=before, initial=start_version,
                         tasks=sorted(REQUIRED), sampled=sorted(sampled), updates=updates, prior_updates=prior_updates,
                         index=index + 1, schedule=schedule(args), queue=queue, optimizer=optimizer.state_dict())
                    version = main_sampler.version = digest(checkpoint)
            reused = []
            for record in group:
                if record.root.parent.resolve() != args.out.resolve():
                    reused.append(record.episode["seed"])
                    continue
                # Only discard transient simulator RGBs in this new rollout after replay.
                # Keep the complete action/state trace, old log probabilities and simulator log.
                for frame in record.root.glob("*.png"):
                    frame.unlink()
            row = dict(case=case, version=before, elapsed=time.monotonic() - start, results=results, reused=reused, **stats)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
    if training:
        if sampled != REQUIRED or updates <= prior_updates:
            raise RuntimeError("Incomplete training or all outcome groups were constant")
        save(model, args.out / "final.pt", stage=f"grpo-{updates}", initial=start_version,
             tasks=sorted(REQUIRED), sampled=sorted(sampled), updates=updates, seed=args.seed,
             recovery=bool(args.starts))
    (args.out / "COMPLETE").touch()


if __name__ == "__main__":
    main()

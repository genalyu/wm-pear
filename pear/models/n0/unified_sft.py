"""SFT on verified demonstration episodes. Updates occur only between episodes."""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from .episode_policy import Recorded, EpisodePolicy, detach_history
from .pear_video import N0Experts
from .sft import adapt_policy
from .motion_balance import action_loss, fit


SUITES = {"libero_goal": 10, "libero_object": 10, "libero_spatial": 10, "libero_10": 10, "libero_90": 90}
MEMORY = ("press_by_number", "cover_blocks")
REQUIRED = {(s, i) for s, n in SUITES.items() for i in range(n)} | {("robodojo", task) for task in MEMORY}
BASE = "mit-han-lab/Qwen3.8-27B-PEAR"


def load_policy(model_path, video_path, *, rank=8, init=None):
    from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

    config = AutoConfig.from_pretrained(model_path)
    if getattr(config, "pear_n0", None):
        raise ValueError("Expected the original PEAR checkpoint")
    count = torch.cuda.device_count()
    if count < 2:
        raise RuntimeError("Reserve one GPU for N0 and one or more for Qwen")
    last = count - 1
    n = config.text_config.num_hidden_layers
    layout = {
        "model.visual": 1, "model.language_model.embed_tokens": 1, "model.language_model.norm": last,
        "model.language_model.rotary_emb": 1, "lm_head": last,
    }
    for i in range(n):
        layout[f"model.language_model.layers.{i}"] = 1 + i * last // n
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=layout, use_kernels=False, attn_implementation="sdpa"
    )
    model.requires_grad_(False)
    # The released visual patch embed uses non-overlapping, unpadded Conv3d patches.
    # On this runtime the native convolution may allocate a large workspace.
    patch = model.model.visual.patch_embed.proj
    if (isinstance(patch, torch.nn.Conv3d) and patch.groups == 1 and patch.padding == (0, 0, 0)
            and patch.stride == patch.kernel_size and patch.dilation == (1, 1, 1)):
        def embed(x):
            if x.shape[1:] != patch.weight.shape[1:]:
                raise ValueError("Expected non-overlapping Qwen3.5 patches")
            return torch.nn.functional.linear(x.flatten(1), patch.weight.flatten(1), patch.bias)[:, :, None, None, None]

        if hasattr(patch, "_old_forward"):
            patch._old_forward = embed
        else:
            patch.forward = embed
    adapt_policy(model.model.language_model, rank)
    model.model.n0 = N0Experts(video_path, config.text_config.hidden_size, "cuda:0",
                               n0_lora_rank=rank, video_only=True)
    torch.nn.init.zeros_(model.model.n0.write.weight)
    world = model.model.n0.world
    if count >= 3:
        world.attention_devices = tuple(torch.device("cuda", 1 + i * last // len(world.attn))
                                        for i in range(len(world.attn)))
        for layer, target in zip(world.attn, world.attention_devices):
            layer.to(target)
    if init:
        restore(model, init)
    if not all(p.is_cuda for p in model.parameters()):
        raise RuntimeError("Unexpected CPU parameter")
    # Disable dropout while keeping gradients on the adapters. Do not checkpoint mutable caches.
    return model.eval(), AutoProcessor.from_pretrained(model_path)


def adapters(model):
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def save(model, path, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {k: v.detach().cpu() for k, v in adapters(model).items()}
    if not params or any("tactile" in k for k in params):
        raise ValueError("Invalid trainable set")
    tmp = path.with_suffix(".partial")
    meta["native_actions"] = getattr(model, "native_actions", False)
    torch.save(dict(base=BASE, video_only=True, meta=meta, params=params), tmp)
    tmp.replace(path)


@torch.no_grad()
def restore(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    params = adapters(model)
    if ckpt["base"] != BASE or not ckpt["video_only"] or ckpt["params"].keys() != params.keys():
        raise ValueError("Mismatched policy checkpoint")
    for key, param in params.items():
        value = ckpt["params"][key]
        if value.shape != param.shape or value.dtype != param.dtype:
            raise ValueError(key)
        param.copy_(value)
    model.native_actions = ckpt["meta"].get("native_actions", False)
    return ckpt["meta"]


def dataset(root, *, smoke=False):
    tasks, seen = {}, set()
    for path in sorted(Path(root).rglob("episode.json")):
        row = Recorded.load(path).episode
        key = row["suite"], row["task"]
        identity = key + (row["source"],)
        if key not in REQUIRED or identity in seen:
            raise ValueError(f"Bad or duplicate training record: {identity}")
        if key[0] == "robodojo":
            expected = f"data/RoboDojo/{key[1]}/arx_x5/data/"
            if (row.get("split") != "train" or row.get("provenance") != "RoboDojo-Benchmark/RoboDojo"
                    or not row["source"].startswith(expected) or len(row.get("source_sha256", "")) != 64
                    or row["success"] is False):
                raise ValueError("RoboDojo requires training layouts")
        elif row["success"] is not True or int(row["source"].split("_")[-1]) in (0, 11, 33, 40):
            raise ValueError("Held out LIBERO trajectory")
        tasks.setdefault(key, []).append(path)
        seen.add(identity)
    if not tasks or (not smoke and tasks.keys() != REQUIRED):
        raise ValueError(f"Missing tasks: {sorted(REQUIRED - tasks.keys())}")
    return tasks


def train_episode(model, processor, record, *, flow_weight, limit=None, balance=None, snapshots=False, travel=False, contrast=0., demo=None, first_index=0):
    from .start_chunks import translation_loss
    from .contrast import reference_action
    row = record.episode
    family = "robodojo" if row["suite"] == "robodojo" else "libero"
    policy = EpisodePolicy(model, processor, family, row["instruction"])
    n = len(row["actions"][:limit])
    clock = policy.session.clock
    nflow = sum(bool(clock.targets(t)) and clock.targets(t)[-1] < len(row["frames"])
                for t in range(0, n * clock.segment, clock.segment))
    ranking = 0.
    ce, video, weighted, aux = 0., 0., 0., 0.
    starts = (n + clock.segments - 1) // clock.segments - 1
    prev = None
    for i, action in enumerate(row["actions"][:n]):
        t = i * clock.segment
        frames, state = record.observation(clock, t)
        labels = record.future(clock, t)
        if contrast:
            reference = reference_action(demo if demo is not None else row["actions"], first_index + i)
            logp, flow, penalty = policy.replay(frames, state, action, targets=labels, contrast=True,
                                                previous=prev, reference=reference)
            ranking += penalty.item() / n
        else:
            logp, flow = policy.replay(frames, state, action, targets=labels)
        ce -= logp.mean().item() / n
        loss = (translation_loss(logp, policy.transcript.codec, action) if travel else
                action_loss(logp, policy.transcript.codec, action, prev, balance)) / n
        weighted += loss.item()
        if contrast:
            loss = loss + penalty * (contrast / n)
            del penalty
        prev = action
        if flow is not None:
            video += flow.item() / nflow
            loss = loss + flow.to(loss.device) * (flow_weight / nflow)
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid training loss")
        loss.backward()
        detach_history(policy.session)
        del flow, logp, loss
        # Auxiliary visual grounding on LIBERO. Treat a recorded state as an independent reset.
        # The real chronological session above is never truncated, replayed, or overwritten.
        if snapshots and family == "libero" and t and clock.qwen(t):
            reset = EpisodePolicy(model, processor, family, row["instruction"])
            first = dict(frames[-1], tick=0)
            lp, _ = reset.replay([first], state, action)
            extra = action_loss(lp, reset.transcript.codec, action, None, balance) / starts
            aux += extra.item()
            (.5 * extra).backward()
            del extra, lp, reset
    return dict(segments=n, forecasts=nflow, numeric_ce=ce, weighted_ce=weighted,
                reset_ce=aux, video_loss=video, contrast_loss=ranking)


@torch.no_grad()
def probe(model, processor, tasks, step):
    """Audit greedy starts on fixed training examples. This is not closed-loop validation."""
    errors, baseline, moving, matched = [], [], 0, 0
    with torch.random.fork_rng():
        torch.manual_seed(1)
        for (suite, task), paths in sorted(tasks.items()):
            if suite != "robodojo" and task not in (0, 1, 2):
                continue
            record = Recorded.load(paths[0])
            row = record.episode
            family = "robodojo" if suite == "robodojo" else "libero"
            policy = EpisodePolicy(model, processor, family, row["instruction"])
            obs, state = record.observation(policy.session.clock, 0)
            action, _, _ = policy.act(obs, state)
            target = row["actions"][0]
            parts = [k for k in target if k.endswith("arm")]
            pairs = [(action[p][q], target[p][q]) for p in parts for q in ("x", "y", "z")]
            errors.extend(abs(a - b) for a, b in pairs)
            baseline.extend(abs(b) for a, b in pairs)
            moving += int(any(abs(a) >= .2 for a, _ in pairs))
            matched += sum(int(a * b > 0 and abs(a) >= .2 and abs(b) >= .2) for a, b in pairs)
            print(json.dumps(dict(probe=step, suite=suite, task=task, predicted=action, target=target)), flush=True)
            del policy
    print(json.dumps(dict(start_audit=step, moving=moving, matching_axes=matched,
                          active_axes=sum(x >= .2 for x in baseline), mae=sum(errors) / len(errors),
                          stationary_mae=sum(baseline) / len(baseline))), flush=True)


def start_training(model, processor, tasks, args, params):
    from .start_chunks import schedule, clip
    opt = torch.optim.AdamW(params, lr=args.lr, foreach=False)
    count = 0
    probe(model, processor, tasks, count)
    for path, start, rng in schedule(tasks, args.start_rounds, args.seed):
        record = Recorded.load(path)
        row, tick = clip(record.episode, start, rng)
        opt.zero_grad(set_to_none=True)
        stats = train_episode(model, processor, Recorded(record.root, row),
                              flow_weight=args.flow_weight, travel=True, contrast=args.contrast,
                              demo=record.episode['actions'], first_index=tick // row['segment'])
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        count += 1
        print(json.dumps(dict(start_step=count, suite=row["suite"], task=row["task"],
                              tick=tick, grad=grad.item(), **stats)), flush=True)
        if count % 256 == 0:
            probe(model, processor, tasks, count)
    probe(model, processor, tasks, count)
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "video", "data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--flow-weight", type=float, default=.1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--init", type=Path, help="Start a new SFT phase from a completed unified adapter")
    p.add_argument("--native-actions", action="store_true", help="Use the native tokenizer for the complete JSON sequence")
    p.add_argument("--start-rounds", type=int, default=0)
    p.add_argument("--balance-motion", action="store_true")
    p.add_argument("--ground-resets", action="store_true")
    p.add_argument("--long-first", action="store_true", help="Start with a long X5 trajectory")
    p.add_argument("--contrast", type=float, default=0., help="Weight for first differing numeric decisions")
    args = p.parse_args()
    if not 0 <= args.contrast <= 10 or (args.contrast and not (args.start_rounds and args.native_actions)):
        p.error("Contrast requires native actions and the chunk curriculum, with a weight in [0,10]")
    if args.start_rounds < 0 or (args.start_rounds and (args.balance_motion or args.ground_resets or args.smoke)):
        p.error("Use --start-rounds on full data without competing reweighting or reset objectives")
    if min(args.lr, args.flow_weight, args.epochs) <= 0:
        p.error("Expected positive loss weight, learning rate and epochs")
    tasks = dataset(args.data, smoke=args.smoke)
    print(json.dumps({"tasks": len(tasks), "episodes": sum(map(len, tasks.values()))}), flush=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.enabled = False
    if args.init and args.resume:
        p.error("Specify init or resume")
    balance = None
    if args.balance_motion:
        balance, audit = fit(Recorded.load(p).episode["actions"] for paths in tasks.values() for p in paths)
        (args.out / "balance.json").write_text(json.dumps(audit, indent=2))
    if args.init:
        info = torch.load(args.init, map_location="meta", weights_only=True)["meta"]
        if not info["stage"].startswith("sft-") or set(map(tuple, info["tasks"])) != REQUIRED:
            raise ValueError("Expected a completed unified SFT")
    model, processor = load_policy(args.model, args.video, init=args.init)
    if args.init and model.native_actions != args.native_actions:
        raise ValueError("Cannot silently change action tokenization when initializing an adapter")
    model.native_actions = args.native_actions
    if args.native_actions:
        from .segment import ActionCodec, family, verify_chunk
        for suite in sorted({k[0] for k in tasks}):
            candidates = (Recorded.load(p).episode["actions"] for k, paths in tasks.items() if k[0] == suite for p in paths)
            actions = next((a for a in candidates if len(a) >= 4), None)
            if actions is None:
                raise ValueError(f"No complete four-segment example for {suite}")
            codec = ActionCodec(processor.tokenizer, family("robodojo" if suite == "robodojo" else "libero")[0])
            verify_chunk(codec, actions[:4])
            print("native chunk verified", suite, flush=True)
    options = dict(balance_motion=args.balance_motion, ground_resets=args.ground_resets)
    if args.contrast:
        options["contrast"] = args.contrast
        options["rivals"] = "previous-half-cycle"
    params = list(adapters(model).values())
    prefix_steps = 0
    if args.start_rounds:
        options["start_rounds"] = args.start_rounds
        if not args.resume:
            prefix_steps = start_training(model, processor, tasks, args, params)
            save(model, args.out / "initialized.pt", stage="partial", steps=0, prefix_steps=prefix_steps,
                 seed=args.seed, long_first=args.long_first, **options)
    opt = torch.optim.AdamW(params, lr=args.lr * (.5 if args.start_rounds else 1.), foreach=False)
    print("trainable", sum(v.numel() for v in params), flush=True)
    step = 0
    if args.resume:
        history = restore(model, args.resume)
        if model.native_actions != args.native_actions:
            raise ValueError("Mismatched action tokenization")
        if (history["stage"] != "partial" or history["seed"] != args.seed or args.smoke
                or args.long_first != history.get("long_first", False)):
            raise ValueError("Training order must match the checkpoint")
        if any(history.get(k, False) != v for k, v in options.items()):
            raise ValueError("Mismatched training objective")
        if history.get("contrast", 0.) != args.contrast:
            raise ValueError("Different contrast coefficient")
        if history.get("start_rounds", 0) != args.start_rounds:
            raise ValueError("Different initialization curriculum")
        prefix_steps = history.get("prefix_steps", 0)
        step = history["steps"]
        if "optimizer" in history:
            opt.load_state_dict(history["optimizer"])
            torch.set_rng_state(history["cpu_rng"])
            torch.cuda.set_rng_state_all(history["cuda_rng"])
        else:
            print("Restored weights only, resetting AdamW", flush=True)
    skip = step
    for epoch in range(args.epochs):
        queue = [path for paths in tasks.values() for path in paths]
        rng.shuffle(queue)
        if args.long_first:
            first = next(x for x in queue if x.parts[-3:] == ("cover_blocks", "episode_0000002", "episode.json"))
            queue.remove(first)
            queue.insert(0, first)
        if skip >= len(queue):
            skip -= len(queue)
            continue
        queue, skip = queue[skip:], 0
        for path in queue[:1 if args.smoke else None]:
            step += 1
            start = time.monotonic()
            record = Recorded.load(path)
            print("begin", step, path, len(record.episode["actions"]), flush=True)
            opt.zero_grad(set_to_none=True)
            stats = train_episode(model, processor, record, flow_weight=args.flow_weight,
                                  limit=5 if args.smoke else None, balance=balance, snapshots=args.ground_resets,
                                  travel=bool(args.start_rounds), contrast=args.contrast)
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if grad.item() <= 0:
                raise ValueError("No gradient")
            opt.step()
            if step % 16 == 0:
                save(model, args.out / "partial.pt", stage="partial", steps=step, seed=args.seed,
                     long_first=args.long_first, optimizer=opt.state_dict(), prefix_steps=prefix_steps, cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(), **options)
            print(json.dumps(dict(peak_mib=[torch.cuda.max_memory_allocated(i) // 2**20
                                            for i in range(torch.cuda.device_count())], epoch=epoch, step=step, task=record.episode["task"],
                                  suite=record.episode["suite"], seconds=time.monotonic() - start,
                                  grad=grad.item(), **stats)), flush=True)
        if args.start_rounds:
            probe(model, processor, tasks, prefix_steps + step)
        name = "smoke" if args.smoke else f"sft-{epoch+1}"
        save(model, args.out / (name + ".pt"), stage=name, steps=step, seed=args.seed,
             prefix_steps=prefix_steps, tasks=sorted(tasks), episodes=sum(map(len, tasks.values())) if not args.smoke else 1, **options)


if __name__ == "__main__":
    main()

"""Paired validation-only diagnostic. Never supply future frames or actions to the policy."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from pear.agent_loop.protocol import JsonBlockProtocol
from .segment import family


def fingerprint(observation, images):
    digest = hashlib.sha256(json.dumps(observation, sort_keys=True).encode())
    for image in images:
        digest.update(str(image.size).encode())
        digest.update(image.tobytes())
    return digest.hexdigest()


def inputs(root, version):
    seen = set()
    for path in sorted(root.glob("valid*/case-*-0/episode.json")):
        row = json.loads(path.read_text())
        if row["split"] != "validation" or row["policy_id"] != version:
            raise ValueError("Expected one frozen validation policy")
        if row["suite"] == "robodojo":
            if (row["layout_set"], row["layout_id"]) != (0, 2):
                raise ValueError("Unexpected X5 validation layout")
        elif row["trial"] != 11:
            raise ValueError("Unexpected LIBERO validation position")
        key = row["suite"], row["task"]
        if key in seen or row["frames"][0]["t"] != 0:
            raise ValueError("Repeated task or non-initial input")
        seen.add(key)
        f = row["frames"][0]
        obs = dict(suite=row["suite"], task=row["task"], instruction=row["instruction"], state=f["state"])
        images = []
        for name in f["rgb"]:
            if Path(name).name != name:
                raise ValueError("Invalid frame")
            with Image.open(path.parent / name) as image:
                images.append(image.convert("RGB"))
        name = "robodojo" if row["suite"] == "robodojo" else "libero"
        if len(images) != len(family(name)[1]):
            raise ValueError("Unexpected camera count")
        yield name, obs, images, fingerprint(obs, images)
    if len(seen) != 7:
        raise ValueError("Incomplete paired observations")


def prompt(tokenizer, name, obs, chunk):
    controller, cameras, template, facts = family(name)
    reminder = "The current camera frames follow. Give the next four actions."
    if not chunk:
        template = (Path(__file__).resolve().parents[2] / "envs/system_prompt.md").read_text()
        reminder = "The current camera frames follow. End your response with one json block containing the next action."
    system = JsonBlockProtocol.system_prompt(template, facts, obs["instruction"])
    text = JsonBlockProtocol.turn_text(obs["state"], reminder)
    blocks = [dict(type="text", text=text)]
    for c in cameras:
        blocks.extend([dict(type="text", text=f"[{c}]"), dict(type="image")])
    return tokenizer.apply_chat_template(
        [dict(role="system", content=system), dict(role="user", content=blocks)],
        tokenize=False, add_generation_prompt=True)


def parse(text, schema, chunk):
    payload = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(text.rpartition("</think>")[2])
    if not payload:
        raise ValueError("Missing JSON")
    result = json.loads(payload[-1])
    actions = result.get("actions") if chunk and isinstance(result, dict) else [result]
    if not isinstance(actions, list) or len(actions) != (4 if chunk else 1):
        raise ValueError("Wrong action count")
    for action in actions:
        JsonBlockProtocol.check_action(action, schema)
    return actions


def log(out, obs, sha, mode, actions, **stats):
    axes = [abs(v[k]) for p, v in actions[0].items() if p.endswith("arm") for k in ("x", "y", "z")] if actions else []
    print(json.dumps(dict(suite=obs["suite"], task=obs["task"], observation=sha,
                          mode=mode, actions=actions, max_axis=max(axes, default=None), **stats),
                     allow_nan=False), file=out, flush=True)


def native(args, pairs, out):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    chunk = args.mode == "four"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=str(args.model.resolve()), attention_backend="TRITON_ATTN",
              mm_encoder_attn_backend="TORCH_SDPA", tensor_parallel_size=2, dtype="bfloat16",
              max_model_len=260096, max_num_seqs=4, max_num_batched_tokens=8192, gpu_memory_utilization=.90,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 3, "video": 0},
              enforce_eager=True, skip_mm_profiling=True, generation_config="vllm")
    experiments = [(False, False, False), (True, False, False)]
    if args.factorial:
        experiments = [(False, greedy, prefill) for greedy in (False, True) for prefill in ((False, True) if chunk else (False,))]
    for think, greedy, prefill in experiments:
        opening = '{"actions": [' if chunk and prefill else ""
        prompts, params = [], []
        for i, (name, obs, images, sha) in enumerate(pairs):
            text = prompt(tokenizer, name, obs, chunk)
            if not think:
                if text.rstrip().endswith("<think>"):
                    text += "\n</think>\n\n"
                text += "```json\n" + opening
            initial = len(tokenizer.encode(text, add_special_tokens=False))
            initial += sum(im.width * im.height // 1024 - 1 for im in images)
            prompts.append(dict(prompt=text, multi_modal_data=dict(image=images)))
            params.append(SamplingParams(temperature=0. if greedy else 1., top_p=1. if greedy else .95, top_k=-1,
                                         max_tokens=min(256000 if think else 2048, 260096 - initial),
                                         seed=1217+i, stop_token_ids=[248046, 248044]))
        for pair, answer in zip(pairs, llm.generate(prompts, params, use_tqdm=False)):
            name, obs, images, sha = pair
            result = answer.outputs[0]
            text = tokenizer.decode(result.token_ids, skip_special_tokens=False)
            if not think:
                text = "```json\n" + opening + text
            try:
                actions = parse(text, family(name)[0].SCHEMA, chunk)
            except (ValueError, TypeError, KeyError, IndexError):
                actions = []
            mode = args.mode + ("_native" if think else "_direct")
            if args.factorial:
                mode += ("_greedy" if greedy else "_sample") + ("_open" if prefill else "")
            log(out, obs, sha, mode, actions,
                generated=len(result.token_ids), stop=result.finish_reason)


def constrained(args, pairs, out):
    import numpy as np
    import torch

    from .episode_policy import EpisodePolicy
    from .unified_sft import load_policy, restore
    from .streaming import Event

    torch.backends.cudnn.enabled = False
    torch.manual_seed(1217)
    model, processor = load_policy(args.model, args.video)
    write = model.model.n0.write.weight
    with torch.no_grad():
        modes = ("base_one", "base_four", "sft_four", "lora_four", "video_four")
        if args.factorial:
            modes = tuple(prefix + suffix for prefix in ("base_one", "base_four", "sft_four")
                          for suffix in ("", "_sample", "_sign", "_sign_sample"))
            for s in (' -', ' ', '"x": -10.0', '"x": 10.0', '{"actions": [{"arm": {"x": 0.0'):
                t = processor.tokenizer
                print(s, [t.decode([k]) for k in t.encode(s, add_special_tokens=False)], flush=True)
        for mode in modes:
            if mode == "sft_four":
                restore(model, args.checkpoint)
                projection = write.clone()
            if mode == "lora_four":
                write.zero_()
            if mode == "video_four":
                write.copy_(projection)
                count = 0
                for layer in model.model.language_model.layers:
                    attn = getattr(layer, "self_attn", None)
                    if attn is not None:
                        for key in ("q_proj", "v_proj"):
                            getattr(attn, key).up.weight.zero_()
                            count += 1
                if not count:
                    raise RuntimeError("No LoRA found")
            for i, (name, obs, images, sha) in enumerate(pairs):
                torch.manual_seed(1217+i)
                model_input = torch.from_numpy(np.stack([np.asarray(im) for im in images]))[None]
                frames = [dict(tick=0, rgb=model_input)]
                policy = EpisodePolicy(model, processor, name, obs["instruction"])
                policy.transcript.codec.joint_sign = "_sign" in mode
                if mode.startswith("base_one"):
                    def single(tick, frames, state):
                        text = prompt(processor.tokenizer, name, obs, False)
                        if text.rstrip().endswith("<think>"):
                            text += "\n</think>\n\n"
                        data = dict(processor(text=[text + "```json\n"], images=list(model_input[0].numpy()),
                                              return_tensors="pt", padding=False))
                        data.pop("attention_mask", None)
                        n = data["input_ids"].size(1)
                        return data, Event(0, n, n, frames, len(images))
                    policy.transcript.prefix = single
                sampling = mode.endswith("_sample")
                generator = torch.Generator(device=policy.device).manual_seed(1217+i)
                action, lp, _ = policy.act(frames, obs["state"], temperature=float(sampling),
                                           generator=generator if sampling else None)
                log(out, obs, sha, mode, [action], mean_logp=lp.mean().item())
                del policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "video", "checkpoint", "validation", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("single", "four", "constrained"), required=True)
    p.add_argument("--factorial", action="store_true")
    args = p.parse_args()
    with args.checkpoint.open("rb") as f:
        version = hashlib.file_digest(f, "sha256").hexdigest()
    pairs = list(inputs(args.validation, version))
    with args.out.open("x") as out:
        (constrained if args.mode == "constrained" else native)(args, pairs, out)


if __name__ == "__main__":
    main()

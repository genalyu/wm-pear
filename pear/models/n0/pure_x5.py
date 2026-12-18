"""Pure PEAR control for X5, using the same simulator and held-out layouts as streaming evaluation."""

import argparse
import json
from pathlib import Path
import subprocess
import time

from PIL import Image

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs.robodojo.controller import MotionController
from .stream_run import cases
from .resume_eval import previous


def generate_inputs(tokenizer, directory, messages, feedback, seed):
    from vllm import SamplingParams

    images = messages["images"]
    frame = feedback["frames"][-1]
    text = JsonBlockProtocol.turn_text(
        frame["state"], "The current camera frames follow. End your response with one json block containing the next action."
    )
    parts = [dict(type="text", text=text)]
    if len(frame["rgb"]) != len(messages["cameras"]):
        raise ValueError("Missing camera")
    for cam, path in zip(messages["cameras"], frame["rgb"]):
        with Image.open(directory / path) as im:
            rgb = im.convert("RGB")
        images.append(rgb)
        parts.extend([dict(type="text", text=f"[{cam}]"), dict(type="image")])
        # Qwen3.8-PEAR uses 32x32 merged patches, 640x480 in the X5 runtime.
        if rgb.height % 32 or rgb.width % 32:
            raise ValueError(f"Unexpected X5 camera grid: {rgb.size}")
        messages["patches"] += (rgb.height // 32) * (rgb.width // 32) - 1
    chunk = tokenizer.apply_chat_template(
        [dict(role="system", content=messages["system"]), dict(role="user", content=parts)],
        tokenize=False, add_generation_prompt=True
    )
    old = messages["prompt"]
    prompt = old + ("\n" + chunk[chunk.rindex("<|im_start|>user"):] if old else chunk)
    messages["prompt"] = prompt
    count = len(tokenizer.encode(prompt, add_special_tokens=False)) + messages["patches"]
    if not old:
        messages["initial"] = count
    left = min(256000 + messages["initial"] - count, 260096 - count)
    if left <= 0:
        return None
    return (dict(prompt=prompt, multi_modal_data=dict(image=list(images))),
            SamplingParams(temperature=1., top_p=.95, top_k=-1, max_tokens=left, seed=seed,
                           stop_token_ids=[248046, 248044]))


class SceneStartError(RuntimeError):
    """The simulator exited without supplying the first observation."""


def trial(llm, tokenizer, directory, launcher, case, seed):
    directory.mkdir()
    base = Path(__file__).resolve().parents[2] / "envs"
    total = 0
    messages = dict(images=[], patches=0, prompt="")
    success, reason = False, None
    with (directory / "sim.log").open("w") as err, (directory / "trace.jsonl").open("w") as log, subprocess.Popen(
        [str(launcher.resolve()), json.dumps(dict(**case, pure=True))], cwd=directory,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True
    ) as worker:
        try:
            turn = 0
            for line in worker.stdout:
                if not line.startswith("OBS "):
                    print(line, file=err, end="")
                    continue
                result = json.loads(line[4:])
                print(json.dumps(result), file=log, flush=True)
                total += len(result["steps"])
                if result["done"]:
                    success = result["success"]
                    reason = "success" if success else "terminal"
                    break
                if not turn:
                    messages["system"] = JsonBlockProtocol.system_prompt(
                        (base / "system_prompt.md").read_text(),
                        (base / "robodojo/environment_prompt.md").read_text().strip(), result["instruction"]
                    )
                    messages["cameras"] = result["cameras"]
                inputs = generate_inputs(tokenizer, directory, messages, result, seed + turn)
                if inputs is None:
                    reason = "context_limit"
                    break
                prompt, params = inputs
                z = llm.generate([prompt], [params], use_tqdm=False)[0].outputs[0]
                answer = tokenizer.decode(z.token_ids, skip_special_tokens=False)
                print(json.dumps(dict(answer=answer, generated=len(z.token_ids))), file=log, flush=True)
                if len(z.token_ids) >= params.max_tokens:
                    reason = "token_budget"
                    break
                try:
                    body = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer.rpartition("</think>")[2])[-1]
                    action = json.loads(body)
                    JsonBlockProtocol.check_action(action, MotionController.SCHEMA)
                except (ValueError, IndexError):
                    reason = "invalid"
                    break
                messages["prompt"] += answer
                print(json.dumps(action, allow_nan=False), file=worker.stdin, flush=True)
                turn += 1
            if not reason:
                if not turn and not (directory / "scene-ready").exists():
                    raise SceneStartError(f"Reset failed before observation: {case}")
                raise RuntimeError("Simulator failed before returning a terminal state")
            if reason in ("success", "terminal"):
                worker.stdin.close()
                for line in worker.stdout:
                    print(line, file=err, end="")
                if worker.wait():
                    raise RuntimeError("Simulator exited abnormally")
        finally:
            if worker.poll() is None:
                worker.terminate()
    return dict(success=success, reason=reason, steps=total, turns=turn, seed=seed)


def main():
    from transformers import AutoTokenizer
    from vllm import LLM

    parser = argparse.ArgumentParser()
    for name in ("layouts", "model", "dojo", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--prior", type=Path, nargs="+", default=[], help="Read-only previous results.jsonl files")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard")
    specs = [c for c in cases(args.split, json.loads(args.layouts.read_text()), 1217) if c["suite"] == "robodojo"]
    seeds = [1217 + i * 10000 for i in range(len(specs))]
    done = previous(args.prior, specs, "pure-pear", seeds)
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=str(args.model.resolve()), attention_backend="TRITON_ATTN",
              mm_encoder_attn_backend="TORCH_SDPA", tensor_parallel_size=2, dtype="bfloat16",
              max_model_len=260096, max_num_seqs=1, max_num_batched_tokens=8192, gpu_memory_utilization=.90,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 1016, "video": 0},
              enforce_eager=True, skip_mm_profiling=True, generation_config="vllm")
    missing = []
    with (args.out / "results.jsonl").open("x") as results:
        for i in range(args.shard, len(specs), args.shards):
            if i in done:
                print(json.dumps(done[i]), file=results, flush=True)
                continue
            start = time.monotonic()
            case = specs[i]
            try:
                result = trial(llm, tokenizer, args.out / f"episode-{i}", args.dojo, case, seeds[i])
            except SceneStartError as exc:
                missing.append(i)
                print(str(exc), flush=True)
                (args.out / "missing.json").write_text(json.dumps(missing))
                if len(missing) >= 3 and missing[-3:] == [i - 2 * args.shards, i - args.shards, i]:
                    raise
                continue
            for frame in (args.out / f"episode-{i}").glob("*.png"):
                frame.unlink()
            row = dict(case=case, results=[result], version="pure-pear", elapsed=time.monotonic() - start)
            print(json.dumps(row), file=results, flush=True)
            print(json.dumps(row), flush=True)
    if missing:
        raise RuntimeError(f"Missing scene indices {missing}. Resume with --prior after fixing simulator inputs.")
    (args.out / "COMPLETE").touch()


if __name__ == "__main__":
    main()

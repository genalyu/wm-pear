"""PEAR Stage 0. Each example is one episode prefix and its observed future clips."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image

from .joint import attach, build, joint_forward
from .stage0_optimizer import Stage0AdamW


def example(row, processor, root, device):
    """Use PEAR's rendered messages and supervise assistant tokens only."""
    import numpy as np

    def image(path):
        with Image.open(root / path) as handle:
            return handle.convert("RGB")

    def frame(files):
        return {
            key: torch.from_numpy(np.stack([np.asarray(image(p)) for p in paths]))[None]
            for key, paths in files.items()
            if key != "tick"
        }

    clips = None
    if "window" in row:
        from .window import Window
        from pear.envs.libero.controller import MotionController

        clock = Window(**row["window"])
        clock.validate(row, MotionController.SCHEMA)
        clips = [[frame(files) for files in clip] for clip in row["observed"]]
    elif "observed" in row:
        raise ValueError("Sensor clips require a window and decision_ticks")
    messages = deepcopy(row["messages"])
    if messages[0]["role"] != "system" or messages[-1]["role"] != "assistant":
        raise ValueError("Expected a complete PEAR transcript ending with the demonstration")
    for message in messages:
        if isinstance(message["content"], list):
            for part in message["content"]:
                if part["type"] == "image":
                    part["image"] = image(part["image"])
    turns = sum(message["role"] == "assistant" for message in messages)
    if len(row["future"]) != turns:
        raise ValueError("Expected one future clip per assistant turn")

    # Tokenize the prompt exactly as at rollout. In an empty reasoning block
    # the tokenizer otherwise merges the first generated newline with the prompt.
    history = messages[:-1]
    inputs = processor.apply_chat_template(
        history, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
    )
    prompt = processor.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    transcript = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not transcript.startswith(prompt):
        raise ValueError("The demonstration does not extend the PEAR generation prompt")
    answer = transcript[len(prompt) :].removesuffix("\n")
    ids = processor.tokenizer.encode(answer, add_special_tokens=False, return_tensors="pt")
    if not ids.numel() or processor.tokenizer.decode(ids[0]) != answer:
        raise ValueError("Expected a lossless assistant completion")
    # Each episode prefix supplies one action target. Old actions remain context.
    inputs["labels"] = torch.cat([torch.full_like(inputs.input_ids, -100), ids], dim=1)
    inputs["input_ids"] = torch.cat([inputs.input_ids, ids], dim=1)
    for name in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if name in inputs:
            tail = inputs[name].new_full(ids.shape, int(name == "attention_mask"))
            inputs[name] = torch.cat([inputs[name], tail], dim=1)
    targets = [[frame(files) for files in clip] for clip in row["future"]]
    inputs = inputs.to(device)
    if clips is not None:
        inputs["sensor_clips"] = clips
    return inputs, [row["instruction"]] * len(targets), targets


def stage0_devices(layer_count, gpu_count):
    """Reserve GPU 0 for the sensory models on hosts with six or more GPUs."""
    if gpu_count < 6:
        return "balanced", None
    last = gpu_count - 1
    layout = {
        "model.visual": 1,
        "model.language_model.embed_tokens": 1,
        "model.language_model.norm": last,
        "model.language_model.rotary_emb": 1,
        "lm_head": last,
    }
    for i in range(layer_count):
        layout[f"model.language_model.layers.{i}"] = 1 + i * last // layer_count
    return layout, "cuda:0"


def adapt_policy(language_model, rank):
    """Only Qwen full-attention q/v projections, leaving its fused recurrent path intact."""
    from .native_model import LowRankLinear

    adapted = []
    for layer in language_model.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for name in ("q_proj", "v_proj"):
            setattr(attn, name, LowRankLinear(getattr(attn, name), rank))
            adapted.append((attn, name))
    if not adapted:
        raise ValueError("No Qwen full-attention projections found")
    return adapted


@torch.no_grad()
def merge_policy(adapted):
    for attn, name in adapted:
        projection = getattr(attn, name)
        delta = projection.up.weight.float() @ projection.down.weight.float()
        projection.base.weight.copy_(projection.base.weight.float() + delta)
        setattr(attn, name, projection.base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bundle", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tactile-sensors", nargs="*", default=[])
    parser.add_argument("--wm-init", type=Path, help="Sensory weights from the frozen-policy stage")
    parser.add_argument("--policy-rank", type=int, default=0, help="Train and merge Qwen LoRA instead of full SFT")
    parser.add_argument("--wm-only", action="store_true", help="Freeze PEAR and train sensory prediction only")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--flow-weight", type=float, default=1.0)
    parser.add_argument("--flow-steps", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.flow_steps < 1 or args.lr <= 0 or args.flow_weight <= 0:
        parser.error("Expected positive training parameters")
    if args.policy_rank < 0 or (args.wm_only and args.policy_rank):
        parser.error("Choose either frozen PEAR or joint policy adaptation")
    if args.output.exists():
        parser.error("Choose a fresh checkpoint directory")
    from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model)
    config = AutoConfig.from_pretrained(args.model)
    layout, expert_device = stage0_devices(config.text_config.num_hidden_layers, torch.cuda.device_count())
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=layout, use_kernels=False
    )
    if getattr(model.config, "pear_n0", None):
        parser.error("Stage 0 starts from the unmodified PEAR base")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("Stage 0 needs the whole model on GPU")
    device = model.get_input_embeddings().weight.device
    model.config.pear_n0 = dict(
        bundle=str(args.bundle.resolve()), tactile_sensors=args.tactile_sensors, rank=8, steps=args.flow_steps
    )
    if args.wm_only or args.policy_rank:
        model.requires_grad_(False)
    adapted = adapt_policy(model.model.language_model, args.policy_rank) if args.policy_rank else []
    attach(model.model, build(model.config, expert_device or str(device)), processor)
    if args.wm_init:
        state = torch.load(args.wm_init, map_location="cpu", weights_only=True, mmap=True)
        model.model.n0.load_state_dict(state, strict=True)
        del state
    else:
        torch.nn.init.zeros_(model.model.n0.write.weight)
    model.train()
    if args.wm_only:
        model.eval()
        model.model.n0.train()
    optimizer = Stage0AdamW(model.parameters(), lr=args.lr)
    step = 0
    for _ in range(args.epochs):
        with args.data.open() as records:
            for line in records:
                if not line.strip():
                    continue
                inputs, tasks, targets = example(json.loads(line), processor, args.data.parent, device)
                optimizer.zero_grad(set_to_none=True)
                out = joint_forward(model, dict(inputs, use_cache=False), tasks, targets=targets)
                ce = out.policy.loss
                flow = torch.stack(out.forecasts).mean().to(ce.device)
                loss = args.flow_weight * flow if args.wm_only else ce + args.flow_weight * flow
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite joint loss")
                loss.backward()
                optimizer.step()
                step += 1
                print(json.dumps(dict(step=step, action=ce.item(), flow=flow.item())), flush=True)
                del out, loss, flow, ce
    if not step:
        raise ValueError("Empty SFT dataset")
    if args.wm_only:
        args.output.mkdir(parents=True)
        torch.save(model.model.n0.state_dict(), args.output / "experts.pt")
        return
    merge_policy(adapted)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()

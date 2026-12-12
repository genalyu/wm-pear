"""PEAR Stage 0. Each example is one episode prefix and its observed future clips."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .joint import attach, build, joint_forward


def example(row, processor, root, device):
    """Use PEAR's rendered messages and supervise assistant tokens only."""
    import numpy as np

    def image(path):
        with Image.open(root / path) as handle:
            return handle.convert("RGB")

    def frame(files):
        return {
            key: torch.from_numpy(np.stack([np.asarray(image(p)) for p in paths]))[None] for key, paths in files.items()
        }

    messages = row["messages"]
    if messages[0]["role"] != "system" or messages[-1]["role"] != "assistant":
        raise ValueError("Expected a complete PEAR transcript ending with the demonstration")
    for message in messages:
        if isinstance(message["content"], list):
            for part in message["content"]:
                if part["type"] == "image":
                    part["image"] = image(part["image"])
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        return_assistant_tokens_mask=True,
        add_generation_prompt=False,
    )
    mask = torch.as_tensor(inputs.pop("assistant_masks"), dtype=torch.bool).reshape_as(inputs.input_ids)
    if not mask.any():
        raise ValueError("The processor returned no assistant action tokens")
    inputs["labels"] = inputs.input_ids.masked_fill(~mask, -100)
    targets = [[frame(files) for files in clip] for clip in row["future"]]
    return inputs.to(device), [row["instruction"]] * len(targets), targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bundle", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tactile-sensors", nargs="*", default=[])
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--flow-weight", type=float, default=1.0)
    parser.add_argument("--flow-steps", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.flow_steps < 1 or args.lr <= 0 or args.flow_weight <= 0:
        parser.error("Expected positive training parameters")
    if args.output.exists():
        parser.error("Choose a fresh checkpoint directory")
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="balanced", use_kernels=False
    )
    if getattr(model.config, "pear_n0", None):
        parser.error("Stage 0 starts from the unmodified PEAR base")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("Stage 0 needs the whole model on GPU")
    device = model.get_input_embeddings().weight.device
    model.config.pear_n0 = dict(
        bundle=str(args.bundle.resolve()), tactile_sensors=args.tactile_sensors, rank=8, steps=args.flow_steps
    )
    attach(model.model, build(model.config, str(device)), processor)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, foreach=False)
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
                loss = ce + args.flow_weight * flow
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite joint loss")
                loss.backward()
                optimizer.step()
                step += 1
                print(json.dumps(dict(step=step, action=ce.item(), flow=flow.item())), flush=True)
                del out, loss, flow, ce
    if not step:
        raise ValueError("Empty SFT dataset")
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()

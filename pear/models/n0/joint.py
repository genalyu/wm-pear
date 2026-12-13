"""Three outputs from one grounded prefix. PEAR always owns the action head."""

import os
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch

from .exchange import exchange, packed_observations
from .pear_video import N0Experts
from .window import bind_observations


@dataclass
class JointOutput:
    policy: object
    forecasts: list


def build(config, device):
    settings = config.pear_n0
    bundle = os.environ.get("N0_BUNDLE", settings["bundle"])
    return N0Experts(
        Path(bundle),
        config.text_config.hidden_size,
        device,
        tactile_sensors=settings["tactile_sensors"],
        n0_lora_rank=settings["rank"],
    )


@contextmanager
def shared_layers(layers, expert, turns, group=None, reduce_partial=None, heads=None):
    observations = expert.observations(turns)
    count = len(expert.world.attn)
    if not 0 < count <= len(layers):
        raise ValueError("Expected at least one Qwen decoder layer per shared block")

    def issue(block):
        if block + 1 == count and heads is not None:
            heads(observations)

    def hook(block):
        def apply(layer, args, output):
            if reduce_partial is not None:
                # PEAR defers its row-parallel sum to the next RMSNorm.
                partial, residual = output
                full = residual + reduce_partial(partial)
                joint = exchange(expert, block, full, observations)
                issue(block)
                return partial, residual + (joint - full)
            h = output[0] if isinstance(output, tuple) else output
            h = exchange(expert, block, h, observations, group)
            issue(block)
            return (h, *output[1:]) if isinstance(output, tuple) else h

        return apply

    with ExitStack() as stack:
        for block in range(count):
            index = (block + 1) * len(layers) // count - 1
            stack.enter_context(layers[index].register_forward_hook(hook(block)))
        yield observations


def attach(base, expert, processor, sequence_group=None):
    """Install on the Qwen base before sharding. Keep PEAR's fused head intact."""
    base.n0 = expert
    original = base.forward

    def forward(self, input_ids=None, **kwargs):
        # Generation may pre-encode images and pass only mm_encoder_outputs.
        # Use the original prompt once to recover boundaries, without encoding it twice.
        source = generation_prefix.get()
        if source is not None:
            generation_prefix.set(None)
            turns = packed_observations(
                source["input_ids"],
                source["pixel_values"],
                source["image_grid_thw"],
                processor,
                [source["input_ids"].shape[-1]],
                source.get("attention_mask"),
            )
            turns = bind_observations(turns, recorded.get(), int(self.n0.world.vae.config.scale_factor_temporal))
            with shared_layers(self.language_model.layers, self.n0, turns, heads=capture.get()):
                return original(input_ids=input_ids, **kwargs)
        pixels = kwargs.get("pixel_values")
        if pixels is None or not pixels.numel():
            return original(input_ids=input_ids, **kwargs)
        boundaries = kwargs.get("cu_seqlens_cpu")
        if boundaries is None:
            boundaries = kwargs.get("cu_seqlens")
        lengths = (
            boundaries.diff().tolist()
            if boundaries is not None
            else [input_ids.shape[-1]] * (input_ids.numel() // input_ids.shape[-1])
        )
        turns = packed_observations(
            input_ids, pixels, kwargs["image_grid_thw"], processor, lengths, kwargs.get("attention_mask")
        )
        if not turns:
            raise ValueError("No PEAR assistant boundary after observation")
        clips = recorded.get()
        if clips is not None:
            turns = bind_observations(turns, clips, int(self.n0.world.vae.config.scale_factor_temporal))
        group = sequence_group() if sequence_group else None
        with shared_layers(self.language_model.layers, self.n0, turns, group, heads=capture.get()):
            result = original(input_ids=input_ids, **kwargs)
            return result

    base.forward = MethodType(forward, base)


generation_prefix = ContextVar("generation_prefix", default=None)
recorded = ContextVar("recorded_sensor_clips", default=None)
capture = ContextVar("grounded_turns", default=None)


def joint_forward(model, inputs, instructions, *, targets=None, steps=None):
    """SFT returns per-turn flow losses, inference returns RGB/tactile clips.
    Targets are private to the flow heads. Neither forecasts nor targets are
    passed into the policy. One instruction is required per observed turn.
    """
    expert = model.model.n0
    outputs = []

    def predict(observations):
        if len(observations) != len(instructions) or (targets is not None and len(targets) != len(observations)):
            raise ValueError("Expected aligned instructions and targets per observed turn")
        for i, (_, prepared, _) in enumerate(observations):
            if targets is None:
                outputs.append(expert.world.sample_flow(prepared, [instructions[i]], steps, return_clip=True))
            else:
                outputs.append(expert.flow_loss(prepared, targets[i], [instructions[i]]))

    with parallel_heads(expert, predict) as launch:
        inputs = dict(inputs)
        history_token = recorded.set(inputs.pop("sensor_clips", None))
        token = capture.set(launch)
        try:
            policy = model(**inputs)
        finally:
            capture.reset(token)
            recorded.reset(history_token)
    if not outputs:
        raise RuntimeError("No shared observation was processed")
    return JointOutput(policy, outputs)


@contextmanager
def parallel_heads(expert, predict):
    """Fork at the final shared block. Join only when returning all heads."""
    device = expert.read.weight.device
    if device.type != "cuda":
        yield predict
        return
    parent = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    keepalive = []

    def launch(observations):
        keepalive.append(observations)
        stream.wait_stream(parent)
        with torch.cuda.stream(stream):
            predict(observations)

    try:
        yield launch
    finally:
        parent.wait_stream(stream)


def install_actor(module):
    from transformers import AutoProcessor

    from verl.utils.ulysses import get_ulysses_sequence_parallel_group

    config = module.config
    processor = AutoProcessor.from_pretrained(config._name_or_path)
    attach(module.model, build(config, "cpu"), processor, get_ulysses_sequence_parallel_group)


@torch.inference_mode()
def generate_window(model, inputs, instruction, sensor_clips, *, steps=None, **generation):
    """One trajectory, full observed prefix. Generate actions and the latest sensory forecast together."""
    expert = model.model.n0
    steps = model.config.pear_n0["steps"] if steps is None else steps
    forecasts = []

    def predict(observations):
        if len(observations) != len(sensor_clips):
            raise ValueError("Each decision needs exactly one recorded interval")
        forecasts.append(expert.world.sample_flow(observations[-1][1], [instruction], steps, return_clip=True))

    if inputs["input_ids"].shape[0] != 1 or not sensor_clips or "past_key_values" in inputs:
        raise ValueError("Expected one full prefix with recorded observations")
    with parallel_heads(expert, predict) as launch:
        source_token = generation_prefix.set(inputs)
        history_token = recorded.set(sensor_clips)
        token = capture.set(launch)
        try:
            ids = model.generate(**inputs, use_cache=True, **generation)
        finally:
            capture.reset(token)
            recorded.reset(history_token)
            generation_prefix.reset(source_token)
    if len(forecasts) != 1:
        raise RuntimeError("Expected one shared prefill and one forecast")
    return JointOutput(ids[:, inputs["input_ids"].shape[1] :], forecasts)


def window_policy(model, processor, *, on_forecast=None, **generation):
    """Adapt a Transformers policy to a timed rollout. Sensor arrays are [views,H,W,C]."""
    device = model.get_input_embeddings().weight.device

    def decide(messages, instruction, clips):
        inputs = processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
        ).to(device)
        observed = [
            [{key: torch.as_tensor(value)[None] for key, value in frame.items() if key != "tick"} for frame in clip]
            for clip in clips
        ]
        result = generate_window(model, inputs, instruction, observed, **generation)
        if on_forecast is not None:
            on_forecast(clips[-1][-1]["tick"], result.forecasts[0])
        return processor.decode(result.policy[0], skip_special_tokens=False)

    return decide

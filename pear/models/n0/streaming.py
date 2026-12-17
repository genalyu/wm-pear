"""Streaming PEAR with the N0 video branch. One session owns one episode.

During SFT a span begins with the newly observed prefix (or the JSON
separator between segments). Its suffix holds teacher-forced action tokens.
During sampling only the prefix is passed initially. Feed action tokens
incrementally with decode(). Never share a session between trajectories.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

import torch
from torch.nn.functional import scaled_dot_product_attention


@dataclass(frozen=True)
class Cadence:
    segment: int = 4
    segments: int = 4
    sample_period: int = 1
    forecast_every: int = 2

    def __post_init__(self):
        if min(self.segment, self.segments, self.sample_period, self.forecast_every) < 1:
            raise ValueError("Invalid sensor or action cadence")
        if self.segment != 4 * self.sample_period or self.forecast_every != 2:
            raise ValueError("N0 consumes four samples and predicts two groups")
        if self.segments % self.forecast_every:
            raise ValueError("Video forecasts must cover a complete action chunk")

    def qwen(self, tick):
        return tick % (self.segments * self.segment) == 0

    def forecast(self, tick):
        return tick % (self.forecast_every * self.segment) == 0

    def observed(self, tick):
        if tick < 0 or tick % self.segment:
            raise ValueError("Not an action boundary")
        return [0] if not tick else list(range(tick - self.segment + self.sample_period,
                                              tick + 1, self.sample_period))

    def targets(self, tick):
        if not self.forecast(tick):
            return []
        return list(range(tick + self.sample_period, tick + self.segment * self.forecast_every + 1,
                          self.sample_period))


@dataclass
class Event:
    tick: int
    prefix: int
    length: int
    frames: list
    qwen_views: int

    def check(self, clock, expected):
        if self.tick != expected or not 0 < self.prefix <= self.length:
            raise ValueError("Out of order event or invalid prefix")
        if [f["tick"] for f in self.frames] != clock.observed(self.tick):
            raise ValueError("Expected only new observations through this tick")
        if any(set(f) != {"tick", "rgb"} or f["rgb"].ndim != 5 or
               f["rgb"].shape[0] != 1 or f["rgb"].shape[-1] != 3 for f in self.frames):
            raise ValueError("Expected RGB views from one trajectory")
        views = self.frames[-1]["rgb"].shape[1]
        if self.qwen_views != (views if clock.qwen(self.tick) else 0):
            raise ValueError("Qwen image cadence mismatch")


def append_suffix(prefix, extra):
    """Append to private decode storage. Never mutate teacher or forecast inputs."""
    extra = extra.to(prefix)
    if torch.is_grad_enabled() or prefix.requires_grad:
        return torch.cat((prefix, extra), dim=1)
    n = prefix.size(1)
    end = n + extra.size(1)
    # Only reuse a view of a buffer allocated here. The first append after
    # each sensory exchange copies the prefix once. Older views stop at n.
    storage = getattr(prefix, "_decode_buffer", None)
    if storage is None or end > storage.size(1):
        storage = prefix.new_empty(1, end + 256, *prefix.shape[2:])
        storage[:, :n].copy_(prefix)
    storage[:, n:end].copy_(extra)
    view = storage[:, :end]
    view._decode_buffer = storage
    return view


def action_attention(world, layer, policy, cache):
    """Only past and current keys are visible within a teacher-forced suffix."""
    if layer not in cache:
        raise ValueError("No observed prefix for this layer")
    proj = world.policy_qkv[layer]
    q, k, v = proj(policy.to(proj.weight)).reshape(
        1, policy.shape[1], 3, world.nheads, world.head_dim
    ).unbind(2)
    pk, pv = cache[layer]
    k = append_suffix(pk, k)
    v = append_suffix(pv, v)
    # Rectangular suffix, with the diagonal aligned at the lower right.
    mask = None
    if q.size(1) > 1:
        mask = torch.ones(q.size(1), k.size(1), device=k.device, dtype=torch.bool).tril(pk.size(1))
    h = scaled_dot_product_attention(q.to(k).transpose(1, 2), k.transpose(1, 2),
                                     v.transpose(1, 2), attn_mask=mask)
    cache[layer] = k, v
    out = world.policy_out[layer]
    return out(h.transpose(1, 2).flatten(2).to(out.weight))


@dataclass
class Session:
    expert: object
    clock: Cadence = field(default_factory=Cadence)
    tick: int = 0
    kv: dict = field(default_factory=dict)
    vae: dict = field(default_factory=dict)
    language: object = None
    failed: bool = False

    def __post_init__(self):
        if set(self.expert.world.experts) != {"video"}:
            raise ValueError("Construct N0Experts with video_only=True")
        if int(self.expert.world.vae.config.scale_factor_temporal) != 4:
            raise ValueError("Unsupported VAE stride")

    def _prepare(self, events):
        ready = []
        world = self.expert.world
        for event in events:
            event.check(self.clock, self.tick)
            clip = [{"rgb": frame["rgb"].to(world.video_embed.weight.device)} for frame in event.frames]
            data = world.prepare(clip, latent_start=self.tick // self.clock.segment, encoder_cache=self.vae)
            data["video"].update(cold_seed=self.tick == 0, seed_frame=clip[-1])
            ready.append((event, data, {"video": data["video"]["hidden"]}))
            self.tick += self.clock.segment
        return ready

    @contextmanager
    def _layers(self, layers, events, forecast):
        if self.failed:
            raise RuntimeError("Discard interrupted episode")
        self.failed = True
        ready = self._prepare(events)
        expert = self.expert
        world = expert.world
        count = len(world.attn)
        if not 0 < count <= len(layers):
            raise ValueError("Invalid shared layer mapping")
        calls = []

        def hook(i):
            def apply(module, args, output):
                if i != len(calls):
                    raise RuntimeError("Shared layer re-entry or skipped layer")
                calls.append(i)
                x = output[0] if isinstance(output, tuple) else output
                if x.size(0) != 1 or (ready and sum(e.length for e, _, _ in ready) != x.size(1)):
                    raise ValueError("Expected one exact sequence")
                parts = []
                offset = 0

                def project(y):
                    return expert.read(y.to(expert.read.weight))

                for event, data, state in ready:
                    boundary = offset + event.prefix
                    end = offset + event.length
                    visible = project(x[:, offset:boundary])
                    parts.append(world.exchange(i, visible, state, data, history=self.kv))
                    if end > boundary:
                        parts.append(action_attention(world, i, project(x[:, boundary:end]), self.kv))
                    if i in data["video"].get("flow_layers", {}):
                        if forecast is None or not self.clock.forecast(event.tick):
                            del data["video"]["flow_layers"][i]
                        elif torch.is_grad_enabled() and torch.cuda.device_count() >= 3:
                            pair = data["video"]["flow_layers"][i]
                            if pair[0].is_cuda and pair[0].numel() * pair[0].element_size() >= 64 * 1024**2:
                                device = torch.device("cuda", 1 + i % (torch.cuda.device_count() - 1))
                                data["video"]["flow_layers"][i] = tuple(z.to(device) for z in pair)
                    offset = end
                if not ready:
                    parts.append(action_attention(world, i, project(x), self.kv))
                if i + 1 == count and forecast is not None:
                    for event, data, _ in ready:
                        if self.clock.forecast(event.tick):
                            forecast((event.tick, data))
                update = expert.write(torch.cat(parts, 1).to(expert.write.weight))
                result = x + update.to(x)
                return (result, *output[1:]) if isinstance(output, tuple) else result
            return apply

        with ExitStack() as stack:
            for i in range(count):
                index = (i + 1) * len(layers) // count - 1
                stack.enter_context(layers[index].register_forward_hook(hook(i)))
            yield
        if len(calls) != count:
            raise RuntimeError("Missing shared attention")
        self.failed = False

    def forward(self, model, inputs, events, *, on_video=None, cache=True):
        """Use an unwrapped Qwen base, with one persistent language and sensory cache."""
        from .joint import parallel_heads

        if model.training and getattr(model, "is_gradient_checkpointing", False):
            raise ValueError("Recomputation cannot mutate an episode cache")
        if not cache and (not events or self.tick):
            raise ValueError("Cache-free training requires an entire episode prefix")
        if "past_key_values" in inputs or "use_cache" in inputs:
            raise ValueError("Session owns the cache")
        grids = inputs.get("image_grid_thw")
        if sum(e.qwen_views for e in events) != (0 if grids is None else len(grids)):
            raise ValueError("Stale or missing Qwen camera inputs")
        with parallel_heads(self.expert, on_video) as launch:
            with self._layers(model.model.language_model.layers, events, launch if on_video else None):
                if "logits_to_keep" in inputs and hasattr(model, "lm_head"):
                    # Accelerate relocates arguments of the outer model to its input GPU.
                    # Select rows where the decoder actually returns its last hidden state.
                    from types import SimpleNamespace

                    kwargs = dict(inputs)
                    keep = kwargs.pop("logits_to_keep")
                    result = model.model(**kwargs, past_key_values=self.language, use_cache=cache)
                    hidden = result.last_hidden_state
                    index = keep.to(hidden.device) if isinstance(keep, torch.Tensor) else slice(-keep, None)
                    logits = model.lm_head(hidden[:, index].to(model.lm_head.weight.device))
                    result = SimpleNamespace(logits=logits, past_key_values=result.past_key_values)
                else:
                    result = model(**inputs, past_key_values=self.language, use_cache=cache)
        if cache:
            self.language = result.past_key_values
            if self.language is None:
                self.failed = True
                raise RuntimeError("No Qwen cache returned")
        return result

    def decode(self, model, inputs):
        if self.language is None:
            raise ValueError("Call forward with the initial frame before decoding")
        return self.forward(model, inputs, [])

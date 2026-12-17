"""One PEAR-27B + N0 video policy, scoring and acting on the same chronological transcript."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .segment import Transcript, score
from .streaming import Session


@contextmanager
def long_context(session):
    """Stage large attention activations on the language shards for long backpropagation windows."""
    device = session.expert.read.weight.device
    layers = session.kv
    if device.type != "cuda" or not torch.is_grad_enabled() or not layers or torch.cuda.device_count() < 3:
        yield
        return
    k = layers[0][0]
    if k.numel() * k.element_size() < 64 * 1024**2:
        yield
        return
    others = [i for i in range(torch.cuda.device_count()) if i != device.index]
    allocated = [0] * len(others)

    def pack(t):
        size = t.numel() * t.element_size()
        if t.device != device or t.ndim != 4 or size < 64 * 1024**2:
            return t.detach()
        i = allocated.index(min(allocated))
        allocated[i] += size
        return (device, t.detach().to(torch.device("cuda", others[i])))

    def unpack(item):
        return item[1].to(item[0]) if isinstance(item, tuple) else item

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


def detach_history(session):
    """Truncate gradients at a segment boundary while retaining the complete episode state."""
    for layer, pair in session.kv.items():
        session.kv[layer] = tuple(x.detach() for x in pair)
    cache = session.language
    if hasattr(cache, "get_recurrent_state") and not hasattr(cache, "_read_snapshot"):
        # This runtime updates the recurrent destination in place. Backward still needs
        # the incoming state to differentiate the new segment.
        import weakref
        read = type(cache).get_recurrent_state
        owner = weakref.ref(cache)

        def snapshot(*args, **kwargs):
            state = read(owner(), *args, **kwargs)
            return state.clone() if isinstance(state, torch.Tensor) else state

        cache.get_recurrent_state = snapshot
        cache._read_snapshot = True
    for layer in getattr(cache, "layers", [cache]):
        for k, v in vars(layer).items():
            if isinstance(v, torch.Tensor) and v.requires_grad:
                setattr(layer, k, v.detach())
            elif isinstance(v, (list, dict)):
                for i, x in (v.items() if isinstance(v, dict) else enumerate(v)):
                    if isinstance(x, torch.Tensor) and x.requires_grad:
                        v[i] = x.detach()


@dataclass
class Recorded:
    root: Path
    episode: dict

    @classmethod
    def load(cls, path):
        path = Path(path)
        d = json.loads(path.read_text())
        family = "robodojo" if d["suite"] == "robodojo" else "libero"
        if (d["segment"], d["chunk"], d["video_stride"], d["hz"]) != (
            4, 16, 1, 25 if family == "robodojo" else 20
        ):
            raise ValueError("Unknown trajectory clock")
        n = len(d["frames"]) - 1
        if n < 1 or len(d["actions"]) != (n + 3) // 4 or any(
            f["t"] != i for i, f in enumerate(d["frames"])
        ):
            raise ValueError("Incomplete trajectory or unexecuted action tail")
        return cls(path.parent, d)

    def frame(self, t):
        images = []
        for file in self.episode["frames"][t]["rgb"]:
            with Image.open(self.root / file) as im:
                images.append(np.array(im.convert("RGB")))
        return {"tick": t, "rgb": torch.from_numpy(np.stack(images))[None]}

    def observation(self, clock, tick):
        frames = [self.frame(i) for i in clock.observed(tick)]
        state = self.episode["frames"][tick]["state"] if clock.qwen(tick) else None
        return frames, state

    def future(self, clock, tick):
        targets = clock.targets(tick)
        if not targets or targets[-1] >= len(self.episode["frames"]):
            return None
        return [{"rgb": self.frame(i)["rgb"]} for i in targets]


class EpisodePolicy:
    def __init__(self, model, processor, name, instruction):
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        self.transcript = Transcript(processor, name, instruction)
        self.session = Session(model.model.n0)
        self.instruction = instruction
        self.position = 0

    def inputs(self, data, keep=1):
        """Assign positions relative to this segment, continuing from the preceding multimodal maximum."""
        data = {k: v.to(self.device) for k, v in data.items()}
        ids = data["input_ids"]
        if "image_grid_thw" in data:
            args = {k: data[k] for k in ("input_ids", "image_grid_thw", "mm_token_type_ids") if k in data}
            pos, _ = self.model.model.get_rope_index(**args)
            span = int(pos.max()) + 1
        else:
            span = ids.shape[1]
            pos = torch.arange(span, device=self.device).view(1, 1, -1).expand(3, 1, -1)
        data["position_ids"] = pos + self.position
        self.position += span
        data["logits_to_keep"] = keep
        return data

    def replay(self, frames, state, action, *, targets=None, temperature=1.):
        stream = self.session
        data, event, decisions = self.transcript.teacher(stream.tick, frames, state, action)
        keep = torch.tensor([event.prefix + d.position - 1 for d in decisions], device=self.device)
        losses = []

        def supervise(pair):
            tick, prepared = pair
            if tick != event.tick or len(targets) != len(stream.clock.targets(tick)):
                raise ValueError("Mismatched video horizon")
            losses.append(stream.expert.flow_loss(prepared, targets, [self.instruction]))

        with long_context(stream):
            result = stream.forward(self.model, self.inputs(data, keep), [event],
                                    on_video=supervise if targets is not None else None)
        if (targets is not None) != bool(losses):
            raise ValueError("Unscheduled video labels")
        return score(result.logits, decisions, temperature), losses[0] if losses else None

    @torch.no_grad()
    def act(self, frames, state, *, temperature=0., generator=None, flow_steps=2):
        if self.model.training or temperature < 0 or flow_steps < 1:
            raise ValueError("Use eval mode with a valid temperature and video horizon")
        stream = self.session
        data, event = self.transcript.prefix(stream.tick, frames, state)
        forecasts, log_probs = [], []

        def predict(pair):
            tick, prepared = pair
            video = stream.expert.world.sample_flow(prepared, [self.instruction], flow_steps, return_clip=True)
            if video["rgb"].shape[2] != len(stream.clock.targets(tick)):
                raise ValueError("Forecast length differs from action timeline")
            forecasts.append(video["rgb"])

        def consume(ids):
            nonlocal data
            if data is None:
                return stream.decode(self.model, self.inputs({"input_ids": torch.tensor([ids])}))
            for key in ("input_ids", "token_type_ids", "mm_token_type_ids"):
                if key in data:
                    extra = torch.tensor([ids]) if key == "input_ids" else data[key].new_zeros(1, len(ids))
                    data[key] = torch.cat((data[key], extra), 1)
            event.length += len(ids)
            inputs = self.inputs(data)
            data = None
            return stream.forward(self.model, inputs, [event], on_video=predict)

        def sample(ids, choices):
            logits = consume(ids).logits[0, -1, list(choices)].float()
            probs = (logits / (temperature or 1.)).log_softmax(-1)
            if generator is not None:
                probs = probs.to(generator.device)
            idx = (torch.multinomial(probs.exp(), 1, generator=generator).item()
                   if temperature else probs.argmax().item())
            log_probs.append(probs[idx])
            return idx

        action, ids, _ = self.transcript.codec.run(sample=sample, finish=consume)
        if self.transcript.codec.run(action)[1] != ids:
            raise ValueError("Noncanonical action cannot be replayed")
        return action, torch.stack(log_probs).cpu(), forecasts[0] if forecasts else None

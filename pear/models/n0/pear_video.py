"""Recover a turn's RGB observations from PEAR's packed Qwen image values."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def video_observation(pixel_values, image_grid_thw, processor):
    """Unmerge the Qwen image patches without interleaving adjacent cameras or turns."""
    patch = processor.patch_size
    merge = processor.merge_size
    temporal = processor.temporal_patch_size
    mean = pixel_values.new_tensor(processor.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = pixel_values.new_tensor(processor.image_std, dtype=torch.float32).view(1, 3, 1, 1)
    chunks = []
    offset = 0
    for t, h, w in image_grid_thw.tolist():
        if t != 1 or h % merge or w % merge:
            raise ValueError(f"Expected a merge-aligned still camera frame, got {(t, h, w)}")
        end = offset + h * w
        blocks = pixel_values[offset:end].reshape(h // merge, w // merge, merge, merge, 3, temporal, patch, patch)
        rgb = blocks[:, :, :, :, :, 0].permute(4, 0, 2, 5, 1, 3, 6).reshape(1, 3, h * patch, w * patch)
        rgb = (rgb.float() * std + mean) * 255
        if chunks and chunks[0].shape[-2:] != rgb.shape[-2:]:
            # NativeWorld consumes 256 x 256 per view. Resize mixed-resolution views
            # before stacking them, as for uniform views in NativeWorld.prepare.
            chunks = [F.interpolate(x, (256, 256), mode="bilinear", align_corners=False) for x in chunks]
            rgb = F.interpolate(rgb, (256, 256), mode="bilinear", align_corners=False)
        chunks.append(rgb)
        offset = end
    if offset != len(pixel_values) or not chunks:
        raise ValueError("the observation grids do not cover the packed RGB patches")
    return {"rgb": torch.cat(chunks).permute(0, 2, 3, 1).unsqueeze(0)}


@dataclass(frozen=True)
class SensoryConfig:
    n0_bundle: str
    production_device: str
    tactile_sensors: tuple
    rgb_sensors: tuple = ("observation.images.top",)
    width: int = 256
    production_dtype: str = "bfloat16"
    n0_lora_rank: int = 8
    frame_chunk_size: int = 2
    video_only: bool = False


class N0Experts(torch.nn.Module):
    """Native N0 sensory experts and the projections for Qwen sequence exchange."""

    def __init__(self, n0_bundle, hidden_size, device, *, tactile_sensors=(), n0_lora_rank=8, video_only=False):
        super().__init__()
        from .native_model import NativeWorld

        if video_only and tactile_sensors:
            raise ValueError("Video-only policy cannot accept tactile inputs")
        cfg = SensoryConfig(str(n0_bundle), device, tuple(tactile_sensors),
                            n0_lora_rank=n0_lora_rank, video_only=video_only)
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with torch.device("cpu"):
                self.world = NativeWorld(cfg)
                self.read = torch.nn.Linear(hidden_size, cfg.width, device=device)
                self.write = torch.nn.Linear(cfg.width, hidden_size, bias=False, device=device)
        finally:
            torch.set_default_dtype(previous_dtype)

    def observations(self, turns, episode_cache=None):
        device = self.world.video_embed.weight.device
        result = []
        references = {} if episode_cache is None else episode_cache.setdefault("references", {})
        raw_history = {} if episode_cache is None else episode_cache.setdefault("raw_history", {})
        encoders = {} if episode_cache is None else episode_cache.setdefault("vae_encoders", {})
        stride = int(self.world.vae.config.scale_factor_temporal)
        for position, frame in turns:
            count = len(self.world.cfg.tactile_sensors)
            if count:
                frame = dict(frame)
                if "tactile" not in frame:
                    views = frame["rgb"]
                    if views.shape[1] <= count:
                        raise ValueError("Expected RGB views followed by all configured tactile views")
                    frame["rgb"], frame["tactile"] = views[:, :-count], views[:, -count:]
                if frame["tactile"].shape[1] != count:
                    raise ValueError("Tactile stream count differs from checkpoint configuration")
                trajectory = position[0]
                reference = references.setdefault(trajectory, frame.get("tactile_reference", frame["tactile"]))
                frame.setdefault("tactile_reference", reference)
            frame = dict(frame)
            incoming = frame.pop("observed_since_decision", None)
            trajectory = position[0]
            history = raw_history.setdefault(trajectory, [])
            previous_count = (len(history) - 1) // stride + 1 if history else 0
            cold_seed = not history
            if cold_seed:
                history.append(frame)
            elif incoming is None:
                # Decision-only environments provide one actual image per turn.
                history[:] = [frame]
                previous_count = 0
            else:
                history.extend(incoming)
            count = (len(history) - 1) // stride + 1
            end = 1 + (count - 1) * stride
            start = min(previous_count, count - 1)
            encoder = encoders.setdefault(trajectory, {})
            if previous_count == 0:
                encoder.clear()
            first = 0 if previous_count == 0 else 1 + (previous_count - 1) * stride
            fresh = count > previous_count
            selected = history[first:end] if fresh else history[end - 1 : end]
            clip = [{key: value.to(device) for key, value in item.items()} for item in selected]
            if "tactile_reference" in frame:
                clip[-1]["tactile_reference"] = frame["tactile_reference"].to(device)
            prepared = self.world.prepare(clip, latent_start=start, encoder_cache=encoder, new_frames=fresh)
            prepared["video"]["cold_seed"] = cold_seed
            prepared["video"]["observed_latent_groups"] = count - start
            prepared["video"]["seed_frame"] = history[end - 1]
            prepared["video"]["observed_prefix_frames"] = history[end:]
            prepared["video"]["has_new_sensory_tokens"] = count > previous_count
            result.append((position, prepared, {k: v["hidden"] for k, v in prepared.items()}))
        return result

    def flow_loss(self, prepared, observed, instructions):
        """Train the native velocity heads on observations following this prefix."""
        from n0_twam.utils.scheduler import FlowMatchScheduler

        schedule = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        schedule.set_timesteps(1000, training=True)
        if isinstance(observed, (list, tuple)):
            stride = int(self.world.vae.config.scale_factor_temporal)
            if not observed or len(observed) % stride:
                raise ValueError("Expected complete causal VAE groups after the decision frame")
            if len(observed) > self.world.cfg.frame_chunk_size * stride:
                raise ValueError("Forecast exceeds the configured N0 horizon")
            frames = [prepared["video"]["seed_frame"], *observed]
            clean = self.world.target_patches(frames, prepared)
        else:
            clean = self.world.target_patches(observed, prepared)
        cold = bool(prepared["video"].get("cold_seed"))
        if cold:
            clean["video"] = torch.cat((prepared["video"]["current"].unsqueeze(1), clean["video"]), dim=1)
        batch = clean["video"].shape[0]
        device = clean["video"].device
        times = schedule.timesteps[torch.randint(len(schedule.timesteps), (batch,))].to(device)
        inputs, targets = {}, {}
        for name, latent in clean.items():
            noise = torch.randn_like(latent)
            inputs[name] = schedule.add_noise(latent, noise, times, t_dim=0)
            targets[name] = schedule.training_target(latent, noise, times)
        if cold:
            inputs["video"][:, 0] = clean["video"][:, 0]
        text = self.world.flow_text(instructions, device)
        velocity = self.world.flow_velocity(prepared, inputs, times, text)
        if cold:
            velocity["video"] = velocity["video"][:, 1:]
            targets["video"] = targets["video"][:, 1:]
        weights = schedule.training_weight(times)
        losses = [
            (weights * (velocity[name].float() - target.float()).square().flatten(1).mean(1)).mean()
            for name, target in targets.items()
        ]
        return torch.stack(losses).mean()

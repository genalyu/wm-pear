"""N₀ video/GlobalTactile rectified flow with a grounded Qwen prefix."""

from collections import OrderedDict
from pathlib import Path

import torch
from torch.nn import functional as F


class NativeSensoryFlow:
    @torch.inference_mode(False)
    @torch.no_grad()
    def flow_text(self, tasks, device):
        """Released umT5 encoder and native projection; keep the server's 512 padded slots."""
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
        from n0_twam.models.utils import load_text_encoder, load_tokenizer

        projection = self.time.text_embedder
        weight = next(projection.parameters())
        device = torch.device(device)
        if weight.device != device:
            raise ValueError("Flow text and the native experts must share a device")
        if not hasattr(self, "_flow_text_encoder"):
            bundle = Path(self.cfg.n0_bundle)
            self._flow_tokenizer = load_tokenizer(str(bundle / "tokenizer"))
            encoder = load_text_encoder(str(bundle / "text_encoder"), weight.dtype, device)
            # Frozen upstream dependency; its 11 GB do not belong in optimizer or run checkpoints.
            object.__setattr__(self, "_flow_text_encoder", encoder.requires_grad_(False).eval())
            self._flow_text_cache = OrderedDict()
        encoder = self._flow_text_encoder
        if next(encoder.parameters()).device != device or next(encoder.parameters()).dtype != weight.dtype:
            encoder.to(device=device, dtype=weight.dtype)
            self._flow_text_cache.clear()
        rows = []
        for task in tasks:
            prompt = prompt_clean(task)
            if prompt not in self._flow_text_cache:
                inputs = self._flow_tokenizer(
                    prompt,
                    padding="max_length",
                    max_length=512,
                    truncation=True,
                    add_special_tokens=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                ).to(device)
                hidden = encoder(inputs.input_ids, inputs.attention_mask).last_hidden_state
                hidden = hidden.masked_fill(~inputs.attention_mask.bool()[:, :, None], 0)
                self._flow_text_cache[prompt] = projection(hidden.to(weight)).detach()
                if len(self._flow_text_cache) > 8:
                    self._flow_text_cache.popitem(last=False)
            self._flow_text_cache.move_to_end(prompt)
            rows.append(self._flow_text_cache[prompt])
        return torch.cat(rows, dim=0)

    @torch.no_grad()
    def target_patches(self, next_obs, prepared):
        """Clean targets in the same normalized, channel-first patch layout as input noise."""
        targets = {}
        _, ph, pw = self.p
        for name, data in prepared.items():
            b, sensors, side, _, _ = data["current"].shape
            key = "rgb" if name == "video" else "tactile"
            frames = next_obs if isinstance(next_obs, (list, tuple)) else [next_obs]
            # PEAR's processor can resize the prefix independently of camera targets.
            # Normalize each frame on its own grid before joining the time dimension.
            resized = []
            for frame in frames:
                raw = frame[key]
                if raw.shape[:2] != (b, sensors):
                    raise ValueError(f"{key} batch or sensor count changed across a target clip")
                image = raw.to(self.video_embed.weight.device).flatten(0, 1).permute(0, 3, 1, 2).float() / 255
                resized.append(F.interpolate(image, size=(side * 32, side * 32), mode="bilinear", align_corners=False))
            pixels = torch.stack(resized, dim=2)
            pixels = 2 * pixels - 1 if name == "video" else pixels - data["ref"][:, :, None].to(pixels)
            z = self.vae.encode(pixels.to(self.video_embed.weight)).latent_dist.mode()
            z = ((z.float() - self.latent_mean) / self.latent_std).to(z)
            z = z[:, :, 1:] if len(frames) > 1 else z
            channels, groups = z.shape[1:3]
            z = z.reshape(b, sensors, channels, groups, side, ph, side, pw)
            targets[name] = z.permute(0, 3, 1, 4, 6, 2, 5, 7).flatten(5)
        return targets

    def flow_velocity(self, prepared, noisy, timesteps, text, *, finalize=False):
        """Joint native expert pass on noisy future patches; the conditioning prefix is read-only."""
        context = prepared["video"]
        layers = context["flow_layers"]
        if len(layers) != len(self.attn):
            raise ValueError("Ground all clean observation and policy layers before denoising")
        names = tuple(prepared)
        b = noisy["video"].shape[0]
        tm, projection = self.time(timesteps.to(text.device).reshape(b, 1), dtype=noisy["video"].dtype)
        states, mods, ropes, texts, output_times = {}, {}, {}, {}, {}
        for name in names:
            x = noisy[name]
            x = x.unsqueeze(1) if x.ndim == 5 else x
            groups = x.shape[1]
            embed = self.video_embed if name == "video" else self.tactile_embed
            tokens = embed(x)
            if name == "tactile":
                sensors = torch.arange(x.shape[2], device=x.device)
                tokens = self.tactile_norm(
                    (tokens + self.tactile_sensor(sensors)[None, None, :, None, None]).float()
                ).to(x)
            expert = self.experts[name]
            states[name] = expert.embed_in(tokens.flatten(1, 4))
            branch_tm, branch_projection = tm, projection
            cold_video = name == "video" and context.get("cold_seed", False)
            if cold_video:
                sample_times = timesteps.reshape(b, 1).expand(-1, groups).clone()
                sample_times[:, 0] = 0
                branch_tm, branch_projection = self.time(sample_times.to(text.device), dtype=x.dtype)
                tokens_per_group = x.shape[2] * x.shape[3] * x.shape[4]
                branch_tm = branch_tm.repeat_interleave(tokens_per_group, dim=1)
                branch_projection = branch_projection.repeat_interleave(tokens_per_group, dim=1)
            output_times[name] = branch_tm
            mods[name] = expert.modulation(branch_projection.unflatten(-1, (6, -1)), branch_tm)
            coords = prepared[name]["future_coords"][:, :, None].expand(-1, -1, groups, -1).clone()
            coords[:, 0] += torch.arange(groups, device=x.device)[None, :, None]
            if cold_video:
                coords[:, 0] -= 1
            ropes[name] = self.rope(coords.flatten(2))[:, :, None]
            texts[name] = expert.text_kv(text)

        for i, attention in enumerate(self.attn):
            queries, keys, values = [], [], []
            prefix_k, prefix_v = layers[i]
            residuals = []
            for name in names:
                block = self.experts[name].blocks[i]
                q, k, v, residual, *gates = block.pre_attn(states[name], mods[name], ropes[name])
                queries.append(q)
                keys.append(k)
                values.append(v)
                residuals.append((block, residual, gates))
            sizes = [q.shape[1] for q in queries]
            k, v = torch.cat(keys, dim=1), torch.cat(values, dim=1)
            if finalize:
                prepared["video"]["imagined_layers"][i] = (k, v)
            device = prefix_k.device if prefix_k.is_cuda else k.device
            hidden = attention(
                torch.cat(queries, dim=1).to(device),
                torch.cat((prefix_k.to(device), k.to(device)), dim=1),
                torch.cat((prefix_v.to(device), v.to(device)), dim=1),
            ).to(k.device)
            for name, chunk, (block, residual, gates) in zip(names, hidden.split(sizes, dim=1), residuals):
                states[name] = block.post_attn(
                    residual, chunk, *gates, texts[name], do_cross_attn=self.experts[name].do_cross_attn
                )

        _, ph, pw = self.p
        velocities = {}
        for name in names:
            sensors, rows, cols, channels = noisy[name].shape[-4:]
            shift, scale = (self.scale_shift[None] + output_times[name][:, :, None]).unbind(2)
            h = self.experts[name].embed_out(states[name])
            h = (self.norm_out(h.float()) * (1 + scale) + shift).to(h)
            out = self.video_out if name == "video" else self.tactile_out
            # The released head emits [patch pixel, channel], while its input
            # projection expects [channel, patch pixel]. Scheduler arithmetic
            # must use the input layout, particularly when patch_size=(1,2,2).
            v = out(h).reshape(b, -1, sensors, rows, cols, ph, pw, channels // (ph * pw))
            v = v.permute(0, 1, 2, 3, 4, 7, 5, 6).flatten(5)
            velocities[name] = v[:, 0] if noisy[name].ndim == 5 else v
        return velocities

    def decode_flow(self, latents, prepared, *, return_clip=False):
        images = {}
        _, ph, pw = self.p
        for name, x in latents.items():
            x = x.unsqueeze(1) if x.ndim == 5 else x
            b, groups, sensors, rows, cols, _ = x.shape
            # Decode the observed seed and the predicted latent as one causal clip.
            # Decoding a future latent alone would apply the VAE's cold first-frame rule.
            paired = torch.cat((prepared[name]["current"].unsqueeze(1), x), dim=1).transpose(1, 2)
            z = paired.reshape(b, sensors, groups + 1, rows, cols, -1, ph, pw)
            z = z.permute(0, 1, 5, 2, 3, 6, 4, 7).reshape(b * sensors, -1, groups + 1, rows * ph, cols * pw)
            z = (z.float() * self.latent_std + self.latent_mean).to(x)
            pixels = self.vae.decode(z, return_dict=False)[0][:, :, 1:].float()
            if pixels.shape[2] != groups * int(self.vae.config.scale_factor_temporal):
                raise ValueError("Future latent did not decode to one complete temporal group")
            pixels = (pixels + 1) * 0.5 if name == "video" else pixels + prepared[name]["ref"][:, :, None]
            clip = pixels.permute(0, 2, 3, 4, 1).unflatten(0, (b, sensors))
            images["rgb" if name == "video" else "tactile"] = (
                clip if return_clip else clip[:, :, self.vae.config.scale_factor_temporal - 1]
            )
        if "tactile" not in images:
            shape = (b, 0, images["rgb"].shape[2], 128, 128, 3) if return_clip else (b, 0, 128, 128, 3)
            images["tactile"] = images["rgb"].new_empty(shape)
        return images

    @torch.no_grad()
    def sample_flow(self, prepared, tasks, steps, *, generator=None, return_clip=False):
        from n0_twam.utils.scheduler import FlowMatchScheduler

        if type(steps) is not int or steps < 1:
            raise ValueError("wm denoising steps must be a positive integer")
        device = prepared["video"]["current"].device
        text = prepared["video"].get("flow_text")
        if text is None:
            text = self.flow_text(tasks, device)
        context = prepared["video"]
        cold = context.get("cold_seed", False)
        now = {}
        for name, data in prepared.items():
            groups = self.cfg.frame_chunk_size + int(cold and name == "video")
            x = data["current"]
            now[name] = torch.randn(
                (x.shape[0], groups, *x.shape[1:]), device=device, dtype=x.dtype, generator=generator
            )
        if cold:
            now["video"][:, 0] = context["current"]
        scheduler = FlowMatchScheduler(num_inference_steps=steps, shift=5.0, sigma_min=0.0, extra_one_step=True)
        for t in scheduler.timesteps:
            velocity = self.flow_velocity(prepared, now, t.expand(len(tasks)), text)
            now = {name: scheduler.step(velocity[name], t, x) for name, x in now.items()}
            if cold:
                now["video"][:, 0] = context["current"]
        # N0 performs a final zero-time cache population *after* the N updates.
        # This forecast is local to the decision. Only observed K/V persist
        # in the next decision’s shared cache.
        prepared["video"]["imagined_layers"] = {}
        self.flow_velocity(prepared, now, torch.zeros(len(tasks), device=device), text, finalize=True)
        if cold:
            now["video"] = now["video"][:, 1:]
        return self.decode_flow(now, prepared, return_clip=return_clip)

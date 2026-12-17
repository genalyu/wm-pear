"""N0 sensory experts for sequence exchange with the Qwen3.8 policy."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .sensory_flow import NativeSensoryFlow


class LowRankLinear(nn.Module):
    """LoRA with alpha=rank, an initially zero residual and a frozen base."""

    def __init__(self, linear, rank):
        super().__init__()
        if not isinstance(linear, nn.Linear) or not 0 < rank <= min(linear.weight.shape):
            raise ValueError("Invalid LoRA rank for target linear projection")
        self.base = linear.requires_grad_(False)
        self.down = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.up = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        output = self.base(inputs)
        return output + self.up(self.down(inputs.to(self.down.weight.dtype))).to(output.dtype)


def _adapt(projections, names, rank):
    if not projections:
        raise ValueError("Checkpoint has no attention projections matching the LoRA targets")
    for module in projections:
        for name in names:
            setattr(module, name, LowRankLinear(getattr(module, name), rank))


class NativeWorld(NativeSensoryFlow, nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from n0_twam.models.utils import load_mot_checkpoint, load_vae

        path = Path(cfg.n0_bundle)
        if (
            not cfg.n0_bundle
            or not (path / "transformer/config.json").is_file()
            or not (path / "vae/config.json").is_file()
        ):
            raise ValueError("n0_bundle must contain transformer/config.json and vae/config.json")
        dtype = getattr(torch, cfg.production_dtype)
        n0 = load_mot_checkpoint(str(path), torch_dtype=dtype, torch_device="cpu")
        names = ("video",) if getattr(cfg, "video_only", False) else ("video", "tactile")
        self.experts = nn.ModuleDict({k: n0.mot.experts[k] for k in names})
        self.attn = n0.mot.shared_attn
        # Every selected token is a valid observation. SDPA keeps samples separate
        # along the batch dimension and can use its unmasked CUDA kernel directly.
        for joint_attn in self.attn:
            joint_attn.set_dense_mask(None)
        self.rope = n0.rope
        self.time = n0.condition_embedder
        # Load the released native task-text projection without adding trainable
        # weights to the published policy/checkpoint schema.
        self.time.text_embedder.requires_grad_(False)
        self.video_embed = n0.patch_embedding_mlp
        if "tactile" in self.experts:
            self.tactile_embed = n0.tactile_patch_embed
            self.tactile_sensor = n0.sensor_id_embed
            self.tactile_norm = n0.tactile_norm
            self.tactile_out = n0.tactile_proj_out
        self.video_out = n0.proj_out
        self.norm_out = n0.norm_out
        self.scale_shift = n0.scale_shift_table
        self.p = tuple(n0.patch_size)
        self.nheads = n0.num_attention_heads
        self.head_dim = n0.attention_head_dim
        self.tactile_pos_offset = n0.tactile_pos_offset
        self.cfg = cfg
        if self.p[0] != 1:
            raise ValueError("Single observation dynamics require a temporal patch size of 1")
        if cfg.n0_lora_rank:
            self.requires_grad_(False)
            targets = [block.attn1 for expert in self.experts.values() for block in expert.blocks]
            _adapt(targets, ("to_q", "to_v"), cfg.n0_lora_rank)
        del n0
        self.vae = load_vae(str(path / "vae"), dtype, cfg.production_device).eval().requires_grad_(False)
        inner = self.nheads * self.head_dim
        self.policy_qkv = nn.ModuleList([nn.Linear(cfg.width, 3 * inner) for _ in self.attn])
        self.policy_out = nn.ModuleList([nn.Linear(inner, cfg.width) for _ in self.attn])
        self.text_context = nn.Linear(cfg.width, inner)
        self.register_buffer(
            "latent_mean",
            torch.tensor(self.vae.config.latents_mean).reshape(1, -1, 1, 1, 1),
        )
        self.register_buffer(
            "latent_std",
            torch.tensor(self.vae.config.latents_std).reshape(1, -1, 1, 1, 1),
        )
        self.to(cfg.production_device)

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        return self

    def prepare(self, frames, *, latent_start=0, encoder_cache=None, new_frames=True):
        result = {}
        for name, key, side in (("video", "rgb", 8), ("tactile", "tactile", 4)):
            if name not in self.experts or key not in frames[-1]:
                continue
            b, sensors = frames[-1][key].shape[:2]
            if not sensors:
                continue
            # Original N0 uses globally referenced tactile deformation RGB. A
            # streaming caller may pass episode-start reference with each obs.
            current_ref = None
            if name == "tactile":
                ref = frames[-1].get("tactile_reference", frames[0]["tactile"])
                current_ref = F.interpolate(
                    ref.flatten(0, 1).permute(0, 3, 1, 2).float() / 255,
                    (side * 32, side * 32),
                    mode="bilinear",
                    align_corners=False,
                )

            def encode(group, name=name, key=key, side=side, current_ref=current_ref):
                cache = encoder_cache.setdefault(name, {}) if encoder_cache is not None else None
                if cache is not None and not new_frames:
                    return cache["last"]
                all_pixels = []
                for frame in group:
                    pix = frame[key].flatten(0, 1).permute(0, 3, 1, 2).float() / 255
                    pix = F.interpolate(
                        pix,
                        (side * 32, side * 32),
                        mode="bilinear",
                        align_corners=False,
                    )
                    all_pixels.append(pix - current_ref if name == "tactile" else 2 * pix - 1)
                videos = torch.stack(all_pixels, dim=2).to(self.video_embed.weight)
                if encoder_cache is None:
                    latent = self.vae.encode(videos).latent_dist.mode()
                else:
                    # Wan encodes one seed and then four frames per latent. Keep
                    # the causal convolution state separately for each sensor type.
                    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

                    if self.vae.config.patch_size is not None:
                        videos = patchify(videos, patch_size=self.vae.config.patch_size)
                    stride = int(self.vae.config.scale_factor_temporal)
                    if "features" not in cache:
                        self.vae.clear_cache()
                        cache["features"] = list(self.vae._enc_feat_map)
                        groups = [videos[:, :, :1], *videos[:, :, 1:].split(stride, dim=2)]
                    else:
                        groups = videos.split(stride, dim=2)
                    encodings = [
                        self.vae.encoder(group, feat_cache=cache["features"], feat_idx=[0])
                        for group in groups
                        if group.shape[2]
                    ]
                    latent = self.vae.quant_conv(torch.cat(encodings, dim=2)).chunk(2, dim=1)[0]
                latent = ((latent.float() - self.latent_mean) / self.latent_std).to(latent)
                if encoder_cache is None:
                    latent = latent[:, :, latent_start:]
                grouped = latent.permute(2, 0, 1, 3, 4).unsqueeze(3)
                if encoder_cache is not None:
                    cache["last"] = grouped[-1:].clone()
                return grouped

            with torch.no_grad():
                grouped = encode(frames)
                steps = grouped.shape[0]
                z = grouped.flatten(0, 1)
            _, c, fz, h, w = z.shape
            _, ph, pw = self.p
            if (fz, h // ph, w // pw) != (1, side, side):
                raise ValueError("Wan VAE / N0 patch geometry differs from expected native N0 grid")
            patch = z[:, :, 0].reshape(steps, b, sensors, c, side, ph, side, pw)
            patch = patch.permute(1, 0, 2, 4, 6, 3, 5, 7).flatten(5)
            projection = self.video_embed if name == "video" else self.tactile_embed
            token = projection(patch)
            if name == "tactile":
                ids = torch.arange(sensors, device=z.device)
                token = self.tactile_norm((token + self.tactile_sensor(ids)[None, None, :, None, None]).float()).to(
                    token
                )
            # Retrieved history stays at its genuine time, sensor and spatial position.
            t, s, y, x = torch.meshgrid(
                torch.arange(steps, device=z.device),
                torch.arange(sensors, device=z.device),
                torch.arange(side, device=z.device),
                torch.arange(side, device=z.device),
                indexing="ij",
            )
            # N0 tiles RGB views along width; tactile sensors share a separate
            # width band and carry their own learned ID embedding.
            width_position = x + (self.tactile_pos_offset if name == "tactile" else side * s)
            coordinates = torch.stack((t + latent_start, y, width_position), -1)
            coordinates = coordinates[None].expand(b, -1, -1, -1, -1, -1)
            tokens = token.flatten(1, 4)
            coords = coordinates.flatten(1, 4).transpose(1, 2)
            # Ground the actual observation at clean time. The future has its own
            # position and noisy time during each subsequent flow evaluation.
            tm, mod = self.time(tokens.new_zeros(b, 1), dtype=tokens.dtype)
            expert = self.experts[name]
            result[name] = dict(
                hidden=expert.embed_in(tokens),
                rope=self.rope(coords)[:, :, None],
                mod=expert.modulation(mod.unflatten(-1, (6, -1)), tm),
                tm=tm,
                future_coords=coords[:, :, -sensors * side * side :].clone(),
                current=patch[:, -1],
                ref=current_ref,
            )
            result[name]["future_coords"][:, 0] += 1
        return result

    def exchange(self, i, policy, state, prepared, *, history=None, offload_history=False):
        if policy.ndim != 3 or policy.shape[1] == 0:
            raise ValueError("expected a nonempty [batch, tokens, width] policy prefix")
        p = self.policy_qkv[i](policy.to(self.policy_qkv[i].weight.dtype)).reshape(
            len(policy), policy.shape[1], 3, self.nheads, self.head_dim
        )
        triples = [p.unbind(2)]
        metadata = {}
        sizes = [policy.shape[1]]
        for name, data in prepared.items():
            ex = self.experts[name]
            block = ex.blocks[i]
            q, k, v, residual, *gates = block.pre_attn(state[name], data["mod"], data["rope"])
            triples.append((q, k, v))
            sizes.append(q.shape[1])
            metadata[name] = (block, residual, gates)
        dtype = triples[-1][0].dtype
        q, k, v = [torch.cat([triple[j].to(dtype) for triple in triples], dim=1) for j in range(3)]
        if not prepared["video"].get("has_new_sensory_tokens", True):
            # Qwen can decide between VAE anchors. The previous sensory K/V
            # remain visible in history, so append only newly observed Qwen tokens.
            if history is None or i not in history:
                raise ValueError("Missing previous sensory cache for an incomplete frame group")
            k, v = k[:, : sizes[0]], v[:, : sizes[0]]
        # Keep each shared K/V bank and its attention backward on the same
        # shard. Only the new rows and their results cross the device boundary.
        source = q.device
        if hasattr(self, "attention_devices"):
            target = self.attention_devices[i]
            q, k, v = q.to(target), k.to(target), v.to(target)
        if history is not None and i in history:
            old_k, old_v = history[i]
            k = torch.cat((old_k.to(k.device), k), dim=1)
            v = torch.cat((old_v.to(v.device), v), dim=1)
        # One dense attention matrix across ALL three token groups. Split
        # the query rows only after each row has attended to every column.
        chunks = self.attn[i](q, k, v).to(source).split(sizes, dim=1)
        text = self.text_context(policy.to(self.text_context.weight.dtype)).to(dtype)
        for (name, (block, residual, gates)), chunk in zip(metadata.items(), chunks[1:]):
            ex = self.experts[name]
            state[name] = block.post_attn(
                residual,
                chunk,
                *gates,
                ex.text_kv(text),
                do_cross_attn=ex.do_cross_attn,
            )
        output = self.policy_out[i](chunks[0].flatten(2).to(self.policy_out[i].weight.dtype))
        if history is not None:
            # Keep long episode prefixes on the host and stage one layer per attention call.
            kv_bytes = k.numel() * k.element_size() + v.numel() * v.element_size()
            pair = (k.cpu(), v.cpu()) if offload_history and kv_bytes >= 128 * 1024**2 else (k, v)
            history[i] = pair
            prepared["video"].setdefault("flow_layers", {})[i] = pair
        return output

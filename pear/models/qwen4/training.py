"""Training-side attachment for the native Transformers Qwen4 video policy."""
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import MethodType
import os

import torch
from transformers import AutoProcessor
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeCausalLMOutputWithPast

from pear.models.kernels import TrainingKernels
from pear.models.policy_head import Fp32Head
from trstack.pear_video import PearVideoExpert
from .ngram import install_ngram_shards
from .video_exchange import apply_video_residual, exchange_layers, packed_observations


@dataclass
class Qwen4PolicyOutput(Qwen4MoeCausalLMOutputWithPast):
    log_probs: torch.Tensor | None = None
    entropy: torch.Tensor | None = None
    topk_log_probs: torch.Tensor | None = None


def policy_forward(
    self, input_ids=None, labels=None, temperature=1.0, shift_labels=None,
    cu_seqlens=None, cu_seqlens_cpu=None, topk_labels=None, **kwargs,
):
    if cu_seqlens is not None:
        kwargs['cu_seqlens'] = cu_seqlens
    if cu_seqlens_cpu is not None:
        kwargs['cu_seqlens_cpu'] = cu_seqlens_cpu
    outputs = self.model(input_ids, **kwargs)
    if shift_labels is None:
        labels = labels if labels is not None else input_ids
        if labels is None:
            raise ValueError('The PEAR policy needs labels or input token IDs')
        shift_labels = torch.roll(labels, shifts=-1, dims=-1)
    ids = shift_labels.unsqueeze(-1)
    if topk_labels is not None:
        ids = torch.cat([ids, topk_labels.to(ids.dtype)], dim=-1)
    log_probs, entropy = self.lm_head(
        outputs[0].flatten(0, 1), ids=ids.flatten(0, 1), temperature=temperature,
    )
    log_probs = log_probs.view(ids.shape)
    return Qwen4PolicyOutput(
        log_probs=log_probs[..., 0].contiguous(),
        entropy=entropy.view(shift_labels.shape),
        topk_log_probs=None if topk_labels is None else log_probs[..., 1:],
        hidden_states=outputs.hidden_states,
    )


def install_video_path(module, processor, bundle):
    if module.config.model_type != 'qwen4_moe':
        raise ValueError('Expected a native Qwen4 MoE actor')
    if not getattr(module.config, 'pear_video_expert', None):
        raise ValueError('The actor checkpoint is missing its video-expert configuration')

    base = module.model
    text = base.language_model
    hidden_size = int(module.config.text_config.hidden_size)
    base.video_expert = PearVideoExpert(bundle, hidden_size, 'cpu')
    video_turns = ContextVar('qwen4_video_turns', default=None)
    model_forward, text_forward = base.forward, text.forward

    @wraps(model_forward)
    def forward(self, input_ids=None, **kwargs):
        pixels, grids = kwargs.get('pixel_values'), kwargs.get('image_grid_thw')
        if pixels is None or not pixels.numel():
            return model_forward(input_ids, **kwargs)
        if grids is None or input_ids is None:
            raise ValueError('Qwen4 video training requires RGB patches, grids and input token IDs')
        boundaries = kwargs.get('cu_seqlens_cpu')
        if boundaries is None:
            boundaries = kwargs.get('cu_seqlens')
        lengths = boundaries.diff().tolist() if boundaries is not None else [input_ids.shape[-1]] * input_ids.shape[0]
        cameras = packed_observations(input_ids, pixels, grids, processor, lengths)
        current = video_turns.set(base.video_expert.observations(cameras))
        try:
            return model_forward(input_ids, **kwargs)
        finally:
            video_turns.reset(current)

    @wraps(text_forward)
    def forward_text(self, *args, **kwargs):
        observations = video_turns.get()
        if observations:
            # Pass observations as explicit checkpoint inputs so recomputation sees the same cameras.
            kwargs['pear_video_observations'] = observations
        return text_forward(*args, **kwargs)

    def bind_layer(layer, block):
        layer_forward = layer.forward

        @wraps(layer_forward)
        def forward_layer(self, *args, pear_video_observations=None, **kwargs):
            hidden = layer_forward(*args, **kwargs)
            if block is None or not pear_video_observations:
                return hidden
            return apply_video_residual(base.video_expert, block, hidden, pear_video_observations, hidden_size)

        layer.forward = MethodType(forward_layer, layer)

    attached = exchange_layers(len(text.layers), len(base.video_expert.world.attn))
    for index, layer in enumerate(text.layers):
        bind_layer(layer, attached.get(index))
    base.forward = MethodType(forward, base)
    text.forward = MethodType(forward_text, text)


class Qwen4VideoTrainingKernels(TrainingKernels):
    @classmethod
    def check_config(cls, engine_config):
        if engine_config.ulysses_parallel_size != 1:
            raise ValueError('Native Qwen4 hyperconnection training requires a Qwen4-specific sequence-parallel backend')

    @classmethod
    def install(cls, module, fp32_residual, use_fused_kernels, fused_kernels_backend):
        if use_fused_kernels:
            Fp32Head.install(module.lm_head)
            module.forward = MethodType(policy_forward, module)
        processor = AutoProcessor.from_pretrained(
            os.environ['PEAR_QWEN4_PROCESSOR'], trust_remote_code=True
        )
        install_ngram_shards(module)
        install_video_path(module, processor, Path(os.environ['PEAR_VIDEO_BUNDLE']))

    @classmethod
    def check_model(cls, use_remove_padding, use_fused_kernels, fused_kernels_backend):
        if not use_fused_kernels or fused_kernels_backend != 'torch':
            raise ValueError('Qwen4 video training needs the PEAR FP32 torch policy-loss head')

    @classmethod
    def install_gpu_backend(cls, module):
        # The Qwen4 model retains native MoE, QSA and Gated DeltaNet implementations.
        return None

    @classmethod
    def install_checkpointing(cls, module):
        return None

    @classmethod
    def run_checked(cls, run, before_rerun):
        return run()

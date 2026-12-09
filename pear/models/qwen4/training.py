"""Training-side attachment for the native Transformers Qwen4 video policy."""
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from types import MethodType
import os

from transformers import AutoProcessor

from pear.models.kernels import TrainingKernels
from trstack.pear_video import PearVideoExpert
from .video_exchange import apply_video_residual, exchange_layers, packed_observations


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
            from pear.models.qwen3_5.trainer.forward_with_torch_backend import ForwardWithTorchBackend
            from pear.models.qwen3_5.trainer.head import Fp32Head

            Fp32Head.install(module.lm_head)
            ForwardWithTorchBackend.install(type(module))
        processor = AutoProcessor.from_pretrained(
            os.environ['PEAR_QWEN4_PROCESSOR'], trust_remote_code=True
        )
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

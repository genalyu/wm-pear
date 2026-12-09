"""PEAR video conditioning for the NVIDIA vLLM Qwen4 policy."""
from collections import OrderedDict
from contextlib import ExitStack
import os
from pathlib import Path

import torch
from transformers import AutoProcessor
from vllm.distributed import get_tensor_model_parallel_rank, get_tp_group
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState

from pear.models.kernels import RolloutKernels
from trstack.pear_video import PearVideoExpert, video_observation
from .video_exchange import (
    apply_video_residual,
    assistant_prefix,
    assistant_turns,
    exchange_layers,
)


class VideoModelState(Qwen4ExpModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.processor = AutoProcessor.from_pretrained(
            vllm_config.model_config.model, trust_remote_code=True
        )
        self.prefix = assistant_prefix(self.processor.tokenizer)
        self.turns = {}
        self.image_cache = OrderedDict()

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        features = sorted(new_req_data.mm_features or [], key=lambda feature: feature.mm_position.offset)
        positions = [feature.mm_position.offset for feature in features]
        frames = []
        for position, begin, end in assistant_turns(new_req_data.prefill_token_ids, positions, self.prefix):
            images = []
            for feature in features[begin:end]:
                data = feature.data
                if data is not None and 'pixel_values' in data and 'image_grid_thw' in data:
                    grid = data['image_grid_thw'].data.reshape(-1, 3).cpu()
                    pixels = data['pixel_values'].data.cpu()
                    patch_count = int(grid.prod(dim=-1).sum())
                    self.image_cache[feature.identifier] = (pixels.reshape(patch_count, -1), grid)
                if feature.identifier not in self.image_cache:
                    raise RuntimeError(f'Qwen4 camera data missing for {feature.identifier}')
                self.image_cache.move_to_end(feature.identifier)
                images.append(self.image_cache[feature.identifier])
            patches, grids = zip(*images, strict=True)
            frames.append((position, video_observation(
                torch.cat(patches), torch.cat(grids), self.processor.image_processor,
            )))
        while len(self.image_cache) > 1024:
            self.image_cache.popitem(last=False)
        self.turns[new_req_data.req_id] = frames

    def remove_request(self, req_id):
        self.turns.pop(req_id, None)
        super().remove_request(req_id)

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        turns = []
        for i, request in enumerate(input_batch.req_ids):
            if not input_batch.is_prefilling_np[i]:
                continue
            start = int(input_batch.num_computed_tokens_np[i])
            end = start + int(input_batch.num_scheduled_tokens[i])
            offset = int(input_batch.query_start_loc_np[i]) - start
            turns.extend((offset + index, frame) for index, frame in self.turns.get(request, ())
                         if start <= index < end)
        inputs['pear_video_turns'] = turns
        return inputs


class Qwen4VideoPolicy(Qwen4ExpForConditionalGeneration):
    hf_to_vllm_mapper = (
        Qwen4ExpForConditionalGeneration.hf_to_vllm_mapper
        | WeightsMapper(orig_to_new_prefix={'model.video_expert.': 'video_expert.'})
    )

    @staticmethod
    def get_model_state_cls():
        return VideoModelState

    def __init__(self, *, vllm_config, prefix='model'):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        if not getattr(config, 'pear_video_expert', None):
            raise ValueError('The rollout requires an initialized Qwen4 + video checkpoint')
        self.pear_hidden_size = int(config.text_config.hidden_size)
        self.video_expert = PearVideoExpert(Path(os.environ['PEAR_VIDEO_BUNDLE']), self.pear_hidden_size, 'cuda')

    def forward(self, *args, pear_video_turns=(), **kwargs):
        if not pear_video_turns:
            return super().forward(*args, **kwargs)

        model = self.language_model.model
        expert = self.video_expert
        observations = expert.observations(pear_video_turns)
        sp = model.use_hc_sequence_parallel
        rank = get_tensor_model_parallel_rank() if sp else 0
        group = get_tp_group().device_group if sp else None

        def exchange(block):
            def hook(layer, inputs, output):
                residual, mlp_output, injection = output
                combined = layer.mlp_hyper_connection.combine(residual, mlp_output, injection)
                result = apply_video_residual(
                    expert, block, combined, observations, self.pear_hidden_size,
                    sequence_offset=rank * combined.shape[0], sequence_group=group,
                )
                return residual + (result - combined), mlp_output, injection
            return hook

        layers = exchange_layers(len(model.layers), len(expert.world.attn))
        with ExitStack() as hooks:
            for i, block in layers.items():
                hooks.enter_context(model.layers[i].register_forward_hook(exchange(block)))
            return super().forward(*args, **kwargs)


class Qwen4VideoRolloutKernels(RolloutKernels):
    @classmethod
    def register(cls):
        if cls.is_enabled():
            ModelRegistry.register_model('Qwen4MoeForConditionalGeneration', Qwen4VideoPolicy)

    @classmethod
    def configure_server(cls, compilation_config, max_num_seqs, max_num_batched_tokens):
        # Camera-conditioned Python hooks operate on prefill requests in eager mode.
        return None

    @classmethod
    def install_worker(cls, vllm_config):
        cls.register()

    @classmethod
    def check_model(cls, model, vllm_config):
        if not isinstance(model, Qwen4VideoPolicy):
            raise RuntimeError('The PEAR Qwen4 video vLLM plugin did not register')

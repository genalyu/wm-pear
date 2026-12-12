"""PEAR vLLM prefill adapter. Token generation and action sampling stay in PEAR."""

from collections import OrderedDict

import torch

from .exchange import assistant_prefix, boundary_newlines, observation_spans
from .pear_video import video_observation


class ObservationState:
    use_n0 = False

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.use_n0 = bool(getattr(vllm_config.model_config.hf_config, "pear_n0", None))
        if self.use_n0:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(vllm_config.model_config.model)
            self.prefix = assistant_prefix(self.processor.tokenizer)
            self.user_prefix = self.processor.tokenizer.encode("<|im_start|>user", add_special_tokens=False)
            self.turns = {}
            self.image_cache = OrderedDict()

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if not self.use_n0:
            return
        ids = new_req_data.prefill_token_ids
        features = sorted(new_req_data.mm_features or [], key=lambda f: f.mm_position.offset)
        positions = [f.mm_position.offset for f in features]
        frames = []
        if features:
            system = self.processor.tokenizer.decode(ids[: positions[0]])
            task = system.rsplit("## TASK", 1)[-1].split("<|im_end|>", 1)[0].strip()
        for span, begin, end in observation_spans(
            ids, positions, self.prefix, self.user_prefix, boundary_newlines(self.processor.tokenizer)
        ):
            images = []
            for feature in features[begin:end]:
                data = feature.data
                if data is not None and "pixel_values" in data and "image_grid_thw" in data:
                    grid = data["image_grid_thw"].data.reshape(-1, 3).cpu()
                    pixels = data["pixel_values"].data.cpu()
                    self.image_cache[feature.identifier] = (pixels.reshape(int(grid.prod(-1).sum()), -1), grid)
                self.image_cache.move_to_end(feature.identifier)
                images.append(self.image_cache[feature.identifier])
            patches, grids = zip(*images, strict=True)
            frame = video_observation(torch.cat(patches), torch.cat(grids), self.processor.image_processor)
            frames.append((span, frame, task))
        while len(self.image_cache) > 1024:
            self.image_cache.popitem(last=False)
        self.turns[new_req_data.req_id] = frames

    def remove_request(self, req_id):
        if self.use_n0:
            self.turns.pop(req_id, None)
        super().remove_request(req_id)

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        if not self.use_n0:
            return inputs
        turns = []
        for i, request in enumerate(input_batch.req_ids):
            if not input_batch.is_prefilling_np[i]:
                continue
            start = int(input_batch.num_computed_tokens_np[i])
            end = start + int(input_batch.num_scheduled_tokens[i])
            offset = int(input_batch.query_start_loc_np[i]) - start
            frames = self.turns.get(request, ())
            if frames and (start or end < frames[-1][0][-1]):
                raise RuntimeError("Partial PEAR prefix lacks the corresponding N0 shared attention state")
            for (_, begin, write, stop), frame, task in frames:
                turns.append(((request, offset + begin, offset + write, offset + stop), frame, task))
        if turns:
            inputs["n0_turns"] = turns
        return inputs


class JointRollout:
    def forward(self, *args, n0_turns=(), **kwargs):
        if not n0_turns:
            return super().forward(*args, **kwargs)
        from vllm.distributed import tensor_model_parallel_all_reduce

        from .joint import parallel_heads, shared_layers

        turns = [(span, frame) for span, frame, _ in n0_turns]

        def predict(observations):
            # All three heads read the same grounded history. PEAR samples only the policy.
            latest = {
                span[0]: (prepared, turn[2]) for (span, prepared, _), turn in zip(observations, n0_turns, strict=True)
            }
            self.n0_forecasts = {
                key: self.n0.world.sample_flow(prepared, [task], self.config.pear_n0["steps"], return_clip=True)
                for key, (prepared, task) in latest.items()
            }

        with (
            parallel_heads(self.n0, predict) as launch,
            shared_layers(
                self.language_model.model.layers,
                self.n0,
                turns,
                reduce_partial=lambda x: tensor_model_parallel_all_reduce(x.float().clone()),
                heads=launch,
            ),
        ):
            return super().forward(*args, **kwargs)

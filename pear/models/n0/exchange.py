"""PEAR observation spans and per-trajectory shared attention."""

from collections.abc import Sequence

import torch

# The tokenizer merges adjacent newlines when the demonstration has empty reasoning.
QWEN_ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>"


def assistant_prefix(tokenizer):
    tokens = tokenizer.encode(QWEN_ASSISTANT_PREFIX, add_special_tokens=False)
    if not tokens:
        raise ValueError("The Qwen processor did not encode the assistant prefix")
    return tuple(tokens)


def assistant_turns(token_ids: Sequence[int], image_positions: Sequence[int], prefix):
    """Yield the last prefix token and image interval of every observed turn."""
    start_image = end_image = 0
    width = len(prefix)
    for start in range(len(token_ids) - width + 1):
        if token_ids[start] != prefix[0] or tuple(token_ids[start : start + width]) != prefix:
            continue
        while end_image < len(image_positions) and image_positions[end_image] < start:
            end_image += 1
        if end_image > start_image:
            yield start + width - 1, start_image, end_image
            start_image = end_image
    if start_image != len(image_positions):
        raise ValueError("A Qwen trajectory has camera frames outside an assistant turn")


def observation_spans(ids, images, prefix, user_prefix, newlines=()):
    begin = 0
    for position, lo, hi in assistant_turns(ids, images, prefix):
        if position + 1 < len(ids) and ids[position + 1] in newlines:
            position += 1
        user_begin = next(
            (i for i in range(images[lo], begin - 1, -1) if list(ids[i : i + len(user_prefix)]) == list(user_prefix)),
            None,
        )
        if user_begin is None:
            raise ValueError("Observation turn lacks its user message boundary")
        yield (0, begin, user_begin, position + 1), lo, hi
        begin = position + 1


def boundary_newlines(tokenizer):
    return {ids[0] for n in (1, 2) if len(ids := tokenizer.encode("\n" * n, add_special_tokens=False)) == 1}


def packed_observations(input_ids, pixels, grids, processor, lengths, attention_mask=None):
    from .pear_video import video_observation

    tokens = input_ids.detach().flatten().cpu().tolist()
    if sum(lengths) != len(tokens):
        raise ValueError("Trajectory lengths do not cover the Qwen actor inputs")
    mask = None
    if attention_mask is not None and attention_mask.ndim == 2:
        mask = attention_mask.detach().flatten().cpu().bool().tolist()
        if len(mask) != len(tokens):
            raise ValueError("Actor attention mask must cover exactly the observed prompt")
    prefix = assistant_prefix(processor.tokenizer)
    vision = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    sizes = grids.detach().cpu().prod(dim=-1).tolist()
    result = []
    seq_begin = grid_begin = patch_begin = 0
    user_prefix = processor.tokenizer.encode("<|im_start|>user", add_special_tokens=False)
    for length in lengths:
        offset = seq_begin
        ids = tokens[offset : offset + length]
        if mask is not None:
            visible = [i for i, valid in enumerate(mask[offset : offset + length]) if valid]
            if not visible:
                seq_begin += length
                continue
            lo, hi = visible[0], visible[-1] + 1
            if hi - lo != len(visible):
                raise ValueError("Expected contiguous non-padding tokens in each actor row")
            ids = ids[lo:hi]
            offset += lo
        images = [i for i, token in enumerate(ids) if token == vision]
        for span, lo, hi in observation_spans(ids, images, prefix, user_prefix, boundary_newlines(processor.tokenizer)):
            if grid_begin + hi - lo > len(sizes):
                raise ValueError("Missing Qwen image grids")
            grid_end = grid_begin + hi - lo
            patch_end = patch_begin + sum(sizes[grid_begin:grid_end])
            rgb = video_observation(
                pixels[patch_begin:patch_end],
                grids[grid_begin:grid_end],
                processor.image_processor,
            )
            result.append((tuple(offset + x for x in span), rgb))
            grid_begin, patch_begin = grid_end, patch_end
        seq_begin += length
    if grid_begin != len(grids) or patch_begin != len(pixels):
        raise ValueError("Unused Qwen camera patches in the actor inputs")
    return result


def exchange(expert, block, hidden, observations, group=None):
    """All queries see all observed tokens. Route each result by its query owner."""
    from torch.distributed.nn.functional import all_gather

    h = hidden.reshape(-1, hidden.shape[-1])
    if group is not None:
        h = torch.cat(all_gather(h, group=group))
    histories = {}
    indices, updates = [], []
    for (trajectory, begin, write, end), prepared, state in observations:
        if not 0 <= begin <= write < end <= len(h):
            raise ValueError("Incomplete observation span in PEAR prefill")
        policy = expert.read(h[begin:end].to(expert.read.weight))[None]
        qwen = expert.world.exchange(block, policy, state, prepared, history=histories.setdefault(trajectory, {}))
        updates.append(expert.write(qwen[0, write - begin :].to(expert.write.weight)))
        indices.append(torch.arange(write, end, device=h.device))
    result = h.index_add(0, torch.cat(indices), torch.cat(updates).to(h))
    if group is not None:
        result = result.chunk(group.size())[group.rank()]
    return result.reshape_as(hidden)

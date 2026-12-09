"""Qwen4 camera grouping and the PEAR video residual across hyperconnections."""
from collections.abc import Sequence

import torch

QWEN4_ASSISTANT_PREFIX = '<|im_start|>assistant\n<think>'


def assistant_prefix(tokenizer):
    tokens = tokenizer.encode(QWEN4_ASSISTANT_PREFIX, add_special_tokens=False)
    if not tokens:
        raise ValueError('The Qwen4 processor did not encode the assistant prefix')
    return tuple(tokens)


def assistant_turns(token_ids: Sequence[int], image_positions: Sequence[int], prefix):
    """Yield the last prefix token and image interval of every observed turn."""
    start_image = end_image = 0
    width = len(prefix)
    for start in range(len(token_ids) - width + 1):
        if token_ids[start] != prefix[0] or tuple(token_ids[start:start + width]) != prefix:
            continue
        while end_image < len(image_positions) and image_positions[end_image] < start:
            end_image += 1
        if end_image > start_image:
            yield start + width - 1, start_image, end_image
            start_image = end_image
    if start_image != len(image_positions):
        raise ValueError('A Qwen4 trajectory has camera frames outside an assistant turn')


def packed_observations(input_ids, pixels, grids, processor, lengths):
    from trstack.pear_video import video_observation

    tokens = input_ids.detach().flatten().cpu().tolist()
    if sum(lengths) != len(tokens):
        raise ValueError('Trajectory lengths do not cover the Qwen4 actor inputs')
    prefix = assistant_prefix(processor.tokenizer)
    vision = processor.tokenizer.convert_tokens_to_ids('<|vision_start|>')
    sizes = grids.detach().cpu().prod(dim=-1).tolist()
    result = []
    seq_begin = grid_begin = patch_begin = 0
    for length in lengths:
        ids = tokens[seq_begin:seq_begin + length]
        images = [i for i, token in enumerate(ids) if token == vision]
        for position, lo, hi in assistant_turns(ids, images, prefix):
            if grid_begin + hi - lo > len(sizes):
                raise ValueError('Missing Qwen4 image grids')
            grid_end = grid_begin + hi - lo
            patch_end = patch_begin + sum(sizes[grid_begin:grid_end])
            rgb = video_observation(
                pixels[patch_begin:patch_end], grids[grid_begin:grid_end],
                processor.image_processor,
            )
            result.append((position + seq_begin, rgb))
            grid_begin, patch_begin = grid_end, patch_end
        seq_begin += length
    if grid_begin != len(grids) or patch_begin != len(pixels):
        raise ValueError('Unused Qwen4 camera patches in the actor inputs')
    return result


def apply_video_residual(expert, block, hidden, observations, hidden_size,
                         sequence_offset=0, sequence_group=None):
    """Read the mean of Qwen4's residual streams and broadcast the shared update."""
    if not observations:
        return hidden
    if hidden.shape[-1] % hidden_size:
        raise ValueError('Qwen4 hyperconnection width does not match its hidden size')
    streams = hidden.reshape(-1, hidden.shape[-1] // hidden_size, hidden_size)
    control = streams.mean(dim=1)
    positions, delta = expert.deltas(
        block, control, observations, sequence_offset=sequence_offset,
        sequence_group=sequence_group,
    )
    correction = delta[:, None, :].expand(-1, streams.shape[1], -1)
    return streams.index_add(0, positions, correction.to(streams)).reshape_as(hidden)


def exchange_layers(num_layers, num_blocks):
    if not 0 < num_blocks <= num_layers:
        raise ValueError('Qwen4 needs at least one decoder layer per video expert block')
    return {(block + 1) * num_layers // num_blocks - 1: block
            for block in range(num_blocks)}

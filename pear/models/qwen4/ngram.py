"""Preserve the official Qwen4 n-gram checkpoint partitions during FSDP."""
import torch
from torch import nn


class Qwen4NGramShard(nn.Embedding):
    """One independently sharded part of the N-gram vocabulary."""


class Qwen4NGramTable(nn.Module):
    def __init__(self, original, shard_count):
        super().__init__()
        if original.num_embeddings % shard_count:
            raise ValueError('Qwen4 n-gram vocabulary is not evenly partitioned')
        self.rows = original.num_embeddings // shard_count
        self.shard_names = tuple(f'shard_{i}' for i in range(shard_count))
        for name in self.shard_names:
            self.add_module(name, Qwen4NGramShard(
                self.rows, original.embedding_dim,
                device=original.weight.device, dtype=original.weight.dtype,
            ))

    @property
    def weight(self):
        # The HF model reads this property's device for input placement.
        return getattr(self, self.shard_names[0]).weight

    def forward(self, indices):
        flat = indices.flatten()
        order = flat.argsort()
        sorted_ids = flat[order]
        upper_limits = torch.arange(1, len(self.shard_names), device=flat.device) * self.rows
        ends = torch.searchsorted(sorted_ids, upper_limits).tolist()
        offsets = [0, *ends, flat.numel()]
        chunks = []
        for shard_number, name in enumerate(self.shard_names):
            begin, end = offsets[shard_number:shard_number + 2]
            # Invoke every shard on every rank, including when its lookup is empty.
            lookup = sorted_ids[begin:end] - shard_number * self.rows
            chunks.append(getattr(self, name)(lookup))
        ordered = torch.cat(chunks, dim=0)
        output = torch.empty_like(ordered).index_copy(0, order, ordered)
        return output.reshape(*indices.shape, ordered.shape[-1])


def install_ngram_shards(module):
    text = module.model.language_model
    shard_count = int(text.config.split_ngram_parts)
    for layer in text.layers:
        if layer.ple is not None:
            ple = layer.ple.ple_embedding
            ple.ngram_embedding = Qwen4NGramTable(ple.ngram_embedding, shard_count)
    module.pear_extra_shard_modules = ('Qwen4NGramShard',)

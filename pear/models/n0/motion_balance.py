"""Importance weights from demonstration actions. Applied only to SFT, never to decoding or GRPO."""

import collections
import math

import torch


def direction(key, value):
    threshold = .2 if key in ("x", "y", "z") else .5 if key == "width" else .02
    return int(value >= threshold) - int(value <= -threshold)


def bucket(part, key, value, previous):
    now = direction(key, value)
    before = None if previous is None else direction(key, previous[part][key])
    # Never identify the first frame as a transition.
    return now, before is not None and before != now


def columns(action, previous):
    for part, field in action.items():
        for key, value in field.items():
            yield (part, key), bucket(part, key, value, previous)


def fit(actions):
    counts = collections.defaultdict(collections.Counter)
    for trajectory in actions:
        prev = None
        for action in trajectory:
            for field, event in columns(action, prev):
                counts[field][event] += 1
            prev = action
    weights, audit = {}, []
    for field, freq in sorted(counts.items()):
        total = sum(freq.values())
        raw = {event: min(6., math.sqrt(total / n)) for event, n in freq.items()}
        norm = sum(freq[event] * scale for event, scale in raw.items()) / total
        for event, scale in raw.items():
            weights[field, event] = scale / norm
            audit.append(dict(field=field, event=event, segments=freq[event], weight=scale / norm))
    if not weights:
        raise ValueError("Empty demonstration statistics")
    return weights, audit


def action_loss(logp, codec, action, previous, weights):
    """Average over controller fields. A long negative numeral cannot dominate by length."""
    if not weights:
        return -logp.mean()
    spans = []
    scales = []
    for part, quantities in codec.schema.items():
        for key in quantities:
            v = action[part][key]
            field = (part, key)
            event = bucket(part, key, v, previous)
            if previous is None and (field, event) not in weights:
                # An auxiliary reset can start at a value seen only on transitions.
                event = (event[0], True)
            scales.append(weights[field, event])
            # Use exact decision counts recorded by the teacher codec, including optional sign and dot.
            spans.append(codec.field_sizes[field])
    if len(logp) != sum(spans):
        raise ValueError("Inconsistent loss mask and teacher decisions")
    scale = logp.new_tensor([s / n for s, n in zip(scales, spans) for _ in range(n)])
    return (-logp * scale).sum() / len(spans)

"""Supervise the decision where a stale command first diverges from a demonstration."""

import math

import torch


def symbols(value, decimals):
    """Numerical choices of ActionCodec in native mode, excluding forced punctuation."""
    number = f"{abs(value):.{decimals}f}"
    negative = math.copysign(1, value) < 0
    # Only nonzero one-digit integer parts branch at the decimal point.
    if number.startswith("0.") or number.index(".") == 2:
        number = number.replace(".", "")
    return [" -" if negative else " ", *number]


def rivals(codec, decisions, action, previous, reference=None):
    if not codec.joint_sign:
        raise ValueError("Contrast requires native number tokens")
    offset = 0
    for part, keys in codec.schema.items():
        for key in keys:
            value = action[part][key]
            digits = codec.precision[key]
            target = symbols(value, digits)
            if len(target) != codec.field_sizes[part, key]:
                raise ValueError("Teacher symbol count mismatch")
            for i, symbol in enumerate(target):
                d = decisions[offset+i]
                if d.choices[d.selected] != codec.alphabet[symbol]:
                    raise ValueError("Teacher decision mismatch")
            # Both rivals are measured commands. Repeated targets, including
            # stable gripper holds, receive no penalty for matching themselves.
            alternatives = [other[part][key] for other in (previous, reference)
                            if other is not None and other[part][key] != value]
            seen = set()
            for alternative in alternatives:
                for i, (a, b) in enumerate(zip(target, symbols(alternative, digits))):
                    if a == b:
                        continue
                    token = codec.alphabet[b]
                    if token not in decisions[offset+i].choices:
                        raise ValueError("Counterexample outside the grammar")
                    pair = (offset+i, token)
                    if pair not in seen:
                        yield pair
                        seen.add(pair)
                    break
            offset += len(target)
    if offset != len(decisions):
        raise ValueError("Extra teacher symbols")


def contrast_loss(logits, decisions, codec, action, previous, reference=None):
    # Only compare at an identical prefix. Subsequent logits are conditioned on
    # the teacher continuation, and cannot score an alternate history.
    pairs = list(rivals(codec, decisions, action, previous, reference))
    if not pairs:
        return logits.new_zeros((), dtype=torch.float32)
    rows, negatives = zip(*pairs)
    positives = [decisions[i].choices[decisions[i].selected] for i in rows]
    idx = torch.tensor([rows, positives, negatives], device=logits.device)
    correct = logits[0, idx[0], idx[1]].float()
    rival = logits[0, idx[0], idx[2]].float()
    fields = len(codec.field_sizes)
    return torch.nn.functional.softplus(rival - correct).sum() / fields


def reference_action(actions, index):
    """A matched negative from the other half of this training demonstration.

    This half-cycle permutation preserves the empirical distribution exactly.
    Reference numbers are loss labels only. They never enter the session.
    """
    if not 0 <= index < len(actions):
        raise IndexError(index)
    return actions[(index + len(actions) // 2) % len(actions)]

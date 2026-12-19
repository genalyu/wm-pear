"""Auxiliary first-chunk SFT with independent starts, followed by complete episodes."""

import random


def schedule(tasks, rounds, seed):
    rng = random.Random(seed)
    for _ in range(rounds):
        batch = []
        for (suite, _task), paths in sorted(tasks.items()):
            for path in paths:
                batch.append((path, 0))
                if suite != "robodojo":
                    # Choose only camera boundaries in the demonstrator's training trajectory.
                    batch.append((path, None))
        rng.shuffle(batch)
        for path, start in batch:
            yield path, start, rng


def clip(row, start, rng):
    """Never strip context from a memory-dependent task or cross an episode boundary."""
    n = len(row["actions"])
    if n < 1 or (len(row["frames"]) - 1 + 3) // 4 != n:
        raise ValueError("Incomplete training trajectory")
    if row["suite"] == "robodojo" and start != 0:
        raise ValueError("X5 memory episodes can only start at zero")
    if start is None:
        start = rng.choice(range(4, n - 3, 4)) if n >= 8 else 0
    if start < 0 or start % 4 or start >= n:
        raise ValueError("Invalid chunk boundary")
    lo, hi = 4 * start, 4 * (start + 4)
    frames = [dict(frame, t=i) for i, frame in enumerate(row["frames"][lo:hi + 1])]
    chunk = dict(row, frames=frames, actions=row["actions"][start:start + 4])
    if "steps" in row:
        chunk["steps"] = row["steps"][lo:hi]
    return chunk, lo


def translation_loss(logp, codec, action):
    """Give each field one vote, with extra weight for demonstrated arm travel."""
    widths = []
    weights = []
    for part, names in codec.schema.items():
        for key in names:
            width = codec.field_sizes[part, key]
            widths.append(width)
            # Preserve stop and contact supervision on every example, including all-zero actions.
            weights.append(2.0 if key in ("x", "y", "z") and abs(action[part][key]) >= .2 else 1.0)
    if sum(widths) != len(logp):
        raise ValueError("Incomplete numeric likelihoods")
    scale = logp.new_tensor([w / n for w, n in zip(weights, widths) for _ in range(n)])
    return -(logp * scale).sum() / len(weights)

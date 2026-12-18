"""Group-relative policy updates on complete trajectories from a single immutable behavior policy."""

import torch

from .episode_policy import EpisodePolicy, detach_history
from .unified_sft import REQUIRED, adapters


def advantages(group, policy_id):
    if len(group) < 2:
        raise ValueError("Need at least two samples of the same scene")
    seen = set()
    keys = set()
    rewards = []
    for record in group:
        d = record.episode
        if (d["policy_id"] != policy_id or d["split"] != "train" or d["temperature"] <= 0
                or not isinstance(d["success"], bool) or len(d["old_logp"]) != len(d["actions"])):
            raise ValueError("Invalid rollout, split or policy version")
        task = d["suite"], d["task"]
        if task not in REQUIRED:
            raise ValueError("Unexpected training task")
        if task[0] == "robodojo":
            if d["layout_set"] != 1 or not 0 <= d["layout_id"] < 10 or d["config_name"] != "arx_x5":
                raise ValueError("Expected a separate X5 training layout")
            scene = (d["layout_set"], d["layout_id"], d["random_seed"], d["config_name"])
        else:
            if d["trial"] in (0, 11, 33, 40) or not 0 <= d["trial"] < 50:
                raise ValueError("Held out or invalid LIBERO trial")
            scene = (d["trial"], d.get("reset_sha256"), d.get("train_limit"))
            if "reset_sha256" in d:
                state = d["frames"][0]["state"]
                scene += (tuple((p, k, v) for p, fields in sorted(state.items()) for k, v in sorted(fields.items())),)
        keys.add((task, scene, d["instruction"], d["temperature"]))
        seen.add(d["seed"])
        rewards.append(float(d["success"]))
    if len(seen) != len(group) or len(keys) != 1:
        raise ValueError("Repeated sampling seed or mixed group")
    r = torch.tensor(rewards)
    return (r - r.mean()) / (r.std(unbiased=False) + 1e-6)


def objective(new, old, advantage, epsilon):
    if new.shape != old.shape or not new.numel() or not torch.isfinite(old).all():
        raise ValueError("Invalid likelihood replay")
    ratio = (new - old).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


@torch.no_grad()
def rescore(model, processor, record):
    """Score the unchanged behavior checkpoint using the same segment kernels as training.

    Decode may use a recurrent single-token kernel and different BF16 reductions.
    Preserve rollout probabilities separately so that drift remains measurable.
    """
    d = record.episode
    family = "robodojo" if d["suite"] == "robodojo" else "libero"
    policy = EpisodePolicy(model, processor, family, d["instruction"])
    reference = []
    drift = []
    for action, rollout in zip(d["actions"], d["old_logp"]):
        obs, state = record.observation(policy.session.clock, policy.session.tick)
        lp, _ = policy.replay(obs, state, action, temperature=d["temperature"])
        lp = lp.cpu()
        original = torch.tensor(rollout)
        if lp.shape != original.shape or not torch.isfinite(lp - original).all():
            raise ValueError("Token count or likelihood mismatch")
        reference.append(lp)
        drift.append((lp - original).abs())
    del policy
    return reference, torch.cat(drift)


def update(model, processor, optimizer, groups, policy_id, epsilon=.2):
    """One on-policy step. Discard sampled groups after changing the policy."""
    if not 0 < epsilon < 1 or model.training:
        raise ValueError("Expected deterministic scoring and 0 < clip < 1")
    valid = []
    seen = set()
    for group in groups:
        adv = advantages(group, policy_id)
        for record in group:
            if record.root in seen:
                raise ValueError("Duplicate episode")
            seen.add(record.root)
        if adv.abs().max():
            valid.append((group, adv))
    optimizer.zero_grad(set_to_none=True)
    if not valid:
        return dict(updated=False, effective_groups=0, trajectories=len(seen))
    total = 0.
    decode_errors, replay_errors = [], []
    for group, adv in valid:
        for record, advantage in zip(group, adv.tolist()):
            d = record.episode
            family = "robodojo" if d["suite"] == "robodojo" else "libero"
            reference, differences = rescore(model, processor, record)
            decode_errors.append(differences)
            policy = EpisodePolicy(model, processor, family, d["instruction"])
            weight = 1. / (len(valid) * len(group) * len(d["actions"]))
            for action, old in zip(d["actions"], reference):
                obs, state = record.observation(policy.session.clock, policy.session.tick)
                new, _ = policy.replay(obs, state, action, temperature=d["temperature"])
                old = old.to(new)
                replay_errors.append((new.detach() - old).abs().cpu())
                loss = weight * objective(new, old, advantage, epsilon)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid importance ratio")
                total += loss.item()
                loss.backward()
                detach_history(policy.session)
                del new, loss
            del policy
    grad = torch.nn.utils.clip_grad_norm_(list(adapters(model).values()), 1., error_if_nonfinite=True)
    if not grad.item():
        raise ValueError("No policy gradient in mixed groups")
    replay_errors, decode_errors = torch.cat(replay_errors), torch.cat(decode_errors)
    optimizer.step()
    return dict(updated=True, effective_groups=len(valid), trajectories=len(seen), loss=total, grad=grad.item(),
                decode_max_error=decode_errors.max().item(), decode_mae=decode_errors.mean().item(),
                replay_max_error=replay_errors.max().item(), replay_mae=replay_errors.mean().item())

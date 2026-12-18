"""Run members of one group on dedicated GPU sets, using one immutable policy version."""

import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from .episode_policy import Recorded
from .stream_collect import collect
from .unified_sft import load_policy, restore


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def partition(devices, count):
    if count < 1 or len(devices) < 2 * count or len(devices) % count or len(set(devices)) != len(devices):
        raise ValueError("Need equal, disjoint GPU sets for policy replicas")
    width = len(devices) // count
    return [",".join(devices[i:i + width]) for i in range(0, len(devices), width)]


def configure(devices, seed):
    os.environ["CUDA_VISIBLE_DEVICES"] = devices
    os.environ["SIM_GPU"] = devices.split(",")[0]
    torch.backends.cudnn.enabled = False
    torch.manual_seed(seed)


class Sampler:
    def __init__(self, args):
        self.version = digest(args.checkpoint)
        self.model, self.processor = load_policy(args.model, args.video, init=args.checkpoint)

    def run(self, checkpoint, requests):
        version = requests[0]["policy_id"]
        if any(r["policy_id"] != version for r in requests):
            raise ValueError("Mismatched sampling versions")
        if self.version != version:
            if digest(checkpoint) != version:
                raise ValueError("Sampling weight checksum changed")
            restore(self.model, checkpoint)
            self.version = version
        for request in requests:
            collect(self.model, self.processor, **request)
        return self.version


def initialize(devices, args):
    global replica
    configure(devices, args.seed)
    replica = Sampler(args)


def sample(checkpoint, requests):
    return replica.run(checkpoint, requests)


@contextmanager
def samplers(args):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if devices is None:
        devices = ",".join(str(i) for i in range(torch.cuda.device_count()))
    groups = partition(devices.split(","), args.replicas)
    if args.replicas > 1 and torch.cuda.is_initialized():
        raise RuntimeError("Assign replicas before initializing CUDA")
    with ExitStack() as stack:
        pools = [
            stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize, initargs=(gpu_set, args)
            )) for gpu_set in groups[1:]
        ]
        configure(groups[0], args.seed)
        main = Sampler(args)
        yield main, pools


def recover_member(previous, request):
    """Reuse only a finished member from this exact checkpoint and training case."""
    if previous is None or request["case"]["split"] != "train":
        return None
    path = previous / Path(request["directory"]).name / "episode.json"
    if not path.is_file():
        return None
    record = Recorded.load(path)
    d = record.episode
    if (d["policy_id"] != request["policy_id"] or d["seed"] != request["seed"]
            or d["temperature"] != request["temperature"] or type(d["success"]) is not bool
            or any(d[k] != v for k, v in request["case"].items())
            or len(d["steps"]) + 1 != len(d["frames"])
            or len(d["old_logp"]) != len(d["actions"])):
        return None
    # Replay may need all images. Never alter a mounted previous job.
    images = [name for frame in d["frames"] for name in frame["rgb"]]
    if any(Path(name).name != name or not (record.root / name).is_file() for name in images):
        return None
    return record


def run_group(main, pools, checkpoint, requests, previous=None):
    count = len(pools) + 1
    if len(requests) < count:
        raise ValueError("Need at least one rollout per sampler")
    records = [recover_member(previous, req) for req in requests]
    pending = [req for rec, req in zip(records, requests) if rec is None]
    if pending:
        futures = [pool.submit(sample, checkpoint, pending[i::count])
                   for i, pool in enumerate(pools, 1) if i < len(pending)]
        version = main.run(checkpoint, pending[::count])
        if any(job.result() != version for job in futures):
            raise RuntimeError("Drifting behavior policy")
    for i, request in enumerate(requests):
        if records[i] is None:
            records[i] = Recorded.load(Path(request["directory"]) / "episode.json")
        else:
            print("recovered member", request["seed"], records[i].root, flush=True)
        data = records[i].episode
        if (data["policy_id"] != main.version or data["seed"] != request["seed"]
                or any(data[k] != v for k, v in request["case"].items())):
            raise RuntimeError("Incorrect rollout identity")
    return records

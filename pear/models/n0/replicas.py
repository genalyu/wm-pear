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


def run_group(main, pools, checkpoint, requests):
    count = len(pools) + 1
    if len(requests) < count:
        raise ValueError("Need at least one rollout per sampler")
    futures = [pool.submit(sample, checkpoint, requests[i::count]) for i, pool in enumerate(pools, 1)]
    version = main.run(checkpoint, requests[::count])
    versions = [job.result() for job in futures]
    if any(v != version for v in versions):
        raise RuntimeError("Drifting behavior policy")
    records = []
    for request in requests:
        record = Recorded.load(Path(request["directory"]) / "episode.json")
        data = record.episode
        if (data["policy_id"] != version or data["seed"] != request["seed"]
                or any(data[k] != v for k, v in request["case"].items())):
            raise RuntimeError("Incorrect rollout identity")
        records.append(record)
    return records

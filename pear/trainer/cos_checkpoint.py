"""Publish immutable FSDP rank snapshots from node SSDs to a shared COS mount."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch


def cpu_snapshot(state):
    if isinstance(state, torch.Tensor):
        return state.detach().to(device='cpu', copy=True)
    if isinstance(state, dict):
        result = state.copy()
        for key, value in state.items():
            result[key] = cpu_snapshot(value)
        if hasattr(state, '_metadata'):
            result._metadata = deepcopy(state._metadata)
        return result
    if isinstance(state, list):
        return [cpu_snapshot(value) for value in state]
    if isinstance(state, tuple):
        values = [cpu_snapshot(value) for value in state]
        return type(state)(*values) if hasattr(state, '_fields') else tuple(values)
    return deepcopy(state)


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def durable_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + '.uploading')
    check = sha256(source)
    shutil.copyfile(source, temp)
    if sha256(temp) != check:
        raise IOError(f'COS checksum mismatch for {destination}')
    os.replace(temp, destination)
    return {'size': source.stat().st_size, 'sha256': check}


def write_json_atomic(path, data):
    temp = path.with_name(path.name + '.publishing')
    temp.write_text(json.dumps(data, sort_keys=True) + '\n')
    os.replace(temp, path)


class RankCheckpointWriter:
    """A bounded background writer per rank.

    Snapshot construction is synchronous so the next optimizer update cannot mutate
    the pending tensors. Disk serialization and COS I/O run on the dedicated thread.
    """

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pear-checkpoint')
        self._previous = None

    def submit(self, *, step, rank, staging_path, cos_path, payloads, metadata=()):
        if self._previous is not None:
            self._previous.result()
        snapshot = {name: cpu_snapshot(state) for name, state in payloads.items()}
        self._previous = self._executor.submit(
            self._publish, step, rank, Path(staging_path), Path(cos_path), snapshot, tuple(metadata)
        )
        return self._previous

    def wait(self):
        if self._previous is not None:
            return self._previous.result()
        return None

    @staticmethod
    def _publish(step, rank, stage, remote, snapshot, metadata):
        stage.mkdir(parents=True, exist_ok=True)
        remote.mkdir(parents=True, exist_ok=True)
        receipt = {}
        copied = []
        for name, data in snapshot.items():
            local = stage / name
            torch.save(data, local)
            receipt[name] = durable_copy(local, remote / name)
            copied.append(local)
        for name in metadata:
            local = stage / name
            files = sorted(local.rglob('*')) if local.is_dir() else (local,)
            for file in files:
                if file.is_file():
                    relative = file.relative_to(stage).as_posix()
                    receipt[relative] = durable_copy(file, remote / relative)
                    copied.append(file)
        marker = remote / f'.rank-{rank:05d}.ready.json'
        write_json_atomic(marker, {'step': step, 'rank': rank, 'files': receipt})
        for file in copied:
            file.unlink()
        return marker

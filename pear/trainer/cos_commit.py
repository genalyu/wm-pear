from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from .cos_checkpoint import durable_copy, write_json_atomic
import time

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback


class COSCheckpointCallback(CheckpointCallback):
    """Commit a training step only after all worker ranks reach COS."""

    def __init__(self, config):
        super().__init__(config)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pear-cos-commit')
        self._previous = None

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if not async_save:
            raise ValueError('COS checkpoint publication requires asynchronous rank writes')
        if self._previous is not None:
            self._previous.result()
        remote_root = Path(self.config.trainer.default_hdfs_dir)
        world_size = self.config.trainer.nnodes * self.config.trainer.n_gpus_per_node
        self._previous = self._executor.submit(
            self._commit, global_step, world_size, Path(checkpoint_dir), remote_root
        )

    def close(self):
        try:
            if self._previous is not None:
                self._previous.result()
        finally:
            self._executor.shutdown(wait=True)

    @staticmethod
    def _commit(step, world_size, local_step, remote_root):
        remote = remote_root / local_step.name
        actor = remote / 'actor'
        receipts = [actor / f'.rank-{rank:05d}.ready.json' for rank in range(world_size)]
        deadline = time.monotonic() + float(os.environ.get('PEAR_COS_CHECKPOINT_TIMEOUT', '7200'))
        while not all(receipt.is_file() for receipt in receipts):
            if time.monotonic() >= deadline:
                missing = [path.name for path in receipts if not path.is_file()]
                raise TimeoutError(f'Step {step} is missing COS checkpoint ranks {missing}')
            time.sleep(2)

        files = {}
        for rank, receipt in enumerate(receipts):
            data = json.loads(receipt.read_text())
            if data['rank'] != rank or data['step'] != step:
                raise ValueError(f'Checkpoint receipt has the wrong rank or step: {receipt}')
            for relative, identity in data['files'].items():
                path = actor / relative
                if not path.resolve().is_relative_to(actor.resolve()) or path.stat().st_size != identity['size']:
                    raise ValueError(f'Checkpoint file does not match its receipt: {path}')
                files[f'actor/{relative}'] = identity

        staged = []
        for entry in (local_step / 'data.pt', local_step / 'transfer_queue'):
            sources = sorted(entry.rglob('*')) if entry.is_dir() else (entry,)
            for source in sources:
                if source.is_file():
                    relative = source.relative_to(local_step).as_posix()
                    files[relative] = durable_copy(source, remote / relative)
                    staged.append(source)
        write_json_atomic(remote / 'checkpoint.ready.json', {'step': step, 'world_size': world_size, 'files': files})
        latest = remote_root / 'latest_checkpointed_iteration.txt'
        temp = latest.with_name(latest.name + '.publishing')
        temp.write_text(f'{step}\n')
        os.replace(temp, latest)
        for source in staged:
            source.unlink()
        print(f'COS checkpoint durable at step {step}: {remote}', flush=True)

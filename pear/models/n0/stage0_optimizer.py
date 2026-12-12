"""Single-process AdamW with FP32 master weights and host-resident moments."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.optim.adam import _multi_tensor_adam


class Stage0AdamW:
    """Use PEAR's precision on a layer-sharded model without a second device copy of the moments.

    Each GPU holds its own masters. Even a large embedding is split into
    bounded slices. Copy the two moment vectors independently so every
    host transfer is contiguous and can overlap with the other streams.
    """

    CHUNK = 8 * 1024 * 1024
    SLOTS = 3

    def __init__(self, parameters, lr):
        self.lr = lr
        self.groups = defaultdict(list)
        self.state = {}
        for p in parameters:
            if not p.requires_grad:
                continue
            if not p.is_cuda or not p.is_contiguous() or p.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("Stage 0 expects contiguous CUDA parameters in BF16 or FP32")
            self.groups[p.device].append(p)
        self.workers = ThreadPoolExecutor(max_workers=len(self.groups))

    def zero_grad(self, *, set_to_none=True):
        for group in self.groups.values():
            for p in group:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    def step(self):
        jobs = []
        for device, group in self.groups.items():
            stream = torch.cuda.current_stream(device)
            jobs.append(self.workers.submit(self._step_device, device, group, stream))
        for job in jobs:
            job.result()

    @torch.no_grad()
    def _step_device(self, device, group, compute):
        with torch.cuda.device(device), torch.cuda.stream(compute):
            params = [p for p in group if p.grad is not None]
            if not params:
                return
            capacity = min(self.CHUNK, max(p.numel() for p in params))
            buffers = [torch.empty((2, capacity), device=device, dtype=torch.float32) for _ in range(self.SLOTS)]
            load, store = torch.cuda.Stream(), torch.cuda.Stream()
            load.wait_stream(compute)
            free = [None] * self.SLOTS
            index = 0
            for p in params:
                if p not in self.state:
                    # For an FP32 module the live parameter itself is its master.
                    self.state[p] = (p.detach().float().view(-1), [], 0)
                master, moments, step = self.state[p]
                grad = p.grad.reshape(-1)
                for part, start in enumerate(range(0, p.numel(), capacity)):
                    param = master[start : start + capacity]
                    size = param.numel()
                    if part == len(moments):
                        moments.append(torch.empty((2, size), dtype=torch.float32, device="cpu", pin_memory=True))
                    host = moments[part]
                    slot = index % self.SLOTS
                    buf = buffers[slot][:, :size]
                    with torch.cuda.stream(load):
                        if free[slot] is not None:
                            load.wait_event(free[slot])
                        if step:
                            for row in range(2):
                                buf[row].copy_(host[row], non_blocking=True)
                        else:
                            buf.zero_()
                        ready = load.record_event()
                    gradient = grad[start : start + size].float()
                    compute.wait_event(ready)
                    _multi_tensor_adam(
                        [param],
                        [gradient],
                        [buf[0]],
                        [buf[1]],
                        [],
                        [torch.tensor(step, dtype=torch.float32, device="cpu")],
                        None,
                        None,
                        amsgrad=False,
                        has_complex=False,
                        beta1=0.9,
                        beta2=0.999,
                        lr=self.lr,
                        weight_decay=0.01,
                        eps=1e-8,
                        maximize=False,
                        capturable=False,
                        differentiable=False,
                        decoupled_weight_decay=True,
                    )
                    if p.dtype != torch.float32:
                        p.view(-1)[start : start + size].copy_(param)
                    updated = compute.record_event()
                    with torch.cuda.stream(store):
                        store.wait_event(updated)
                        for row in range(2):
                            host[row].copy_(buf[row], non_blocking=True)
                        free[slot] = store.record_event()
                    index += 1
                self.state[p] = master, moments, step + 1
            store.synchronize()
            compute.wait_stream(store)

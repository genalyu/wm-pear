"""Token log probabilities and entropy through a streamed FP32 policy head."""

import torch


class Fp32HeadLogProbs(torch.autograd.Function):
    """The log-probs at given ids and the entropy of the lm_head's logits, in fp32, a chunk of rows at a time."""

    CHUNK_ROWS = 4096  # rows per chunk of fp32 logits: 4 GB at Qwen3.5's vocabulary, and the chunk's GEMMs stay large

    @staticmethod
    def forward(ctx, hidden_states, weight, ids, temperature):
        n = hidden_states.shape[0]
        log_probs = hidden_states.new_empty(ids.shape, dtype=torch.float32)
        log_normalizers = hidden_states.new_empty(n, dtype=torch.float32)
        entropy = hidden_states.new_empty(n, dtype=torch.float32)

        for rows in Fp32HeadLogProbs.chunks(n):
            logits = Fp32HeadLogProbs.logits(hidden_states[rows], weight, temperature)
            Fp32HeadLogProbs.write_log_probs(logits, rows, ids, log_normalizers, log_probs)

            # H = -sum_v p_v log p_v; lse - sum_v p_v z_v would cancel in fp32
            log_p = logits.sub_(log_normalizers[rows, None])
            entropy[rows] = -log_p.exp().mul_(log_p).sum(-1)

        ctx.save_for_backward(hidden_states, weight, ids, log_normalizers, entropy)
        ctx.temperature = temperature
        ctx.set_materialize_grads(False)  # an unused entropy gets no gradient pass

        return log_probs, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_probs, grad_entropy):
        hidden_states, weight, ids, log_normalizers, entropy = ctx.saved_tensors
        grad_hidden_states = torch.empty_like(hidden_states)
        grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)

        for rows in Fp32HeadLogProbs.chunks(hidden_states.shape[0]):
            # dL/dz = g - p sum_j g_j for the log-probs at ids, and - p (log p + H) g_H for the entropy
            log_p = Fp32HeadLogProbs.logits(hidden_states[rows], weight, ctx.temperature).sub_(
                log_normalizers[rows, None]
            )
            probs = log_p.exp()
            grad_logits = probs * -grad_log_probs[rows].sum(-1, keepdim=True)
            if grad_entropy is not None:
                grad_logits -= log_p.add_(entropy[rows, None]).mul_(probs).mul_(grad_entropy[rows, None])

            # one scatter per column: a row's ids can coincide (a label among the head ids), and the atomic adds of
            # one call to the same element land in a varying order
            for column in range(ids.shape[1]):
                grad_logits.scatter_add_(1, ids[rows, column, None], grad_log_probs[rows, column, None])

            grad_logits = grad_logits.div_(ctx.temperature).to(hidden_states.dtype)
            Fp32HeadLogProbs.write_gradients(grad_logits, rows, hidden_states, weight, grad_hidden_states, grad_weight)

        return grad_hidden_states, grad_weight.to(weight.dtype), None, None

    @staticmethod
    def chunks(count: int):
        """The slices of count rows, a chunk of logits at a time."""
        for start in range(0, count, Fp32HeadLogProbs.CHUNK_ROWS):
            yield slice(start, start + Fp32HeadLogProbs.CHUNK_ROWS)

    @staticmethod
    def logits(hidden_states, weight, temperature):
        """One chunk's logits: the products of the bf16 values summed in fp32 and left in fp32."""
        return torch.mm(hidden_states, weight.t(), out_dtype=torch.float32).div_(temperature)

    @staticmethod
    def write_log_probs(logits, rows, ids, log_normalizers, log_probs) -> None:
        """A chunk's log-normalizers and its log-probs at the ids, from its logits."""
        log_normalizers[rows] = logits.logsumexp(-1)
        log_probs[rows] = logits.gather(1, ids[rows]) - log_normalizers[rows, None]

    @staticmethod
    def write_gradients(grad_logits, rows, hidden_states, weight, grad_hidden_states, grad_weight) -> None:
        """A chunk's hidden gradient and its part of the weight's, summed in fp32, from its logits' gradient."""
        grad_hidden_states[rows] = grad_logits @ weight
        torch.addmm(grad_weight, grad_logits.t(), hidden_states[rows], out_dtype=torch.float32, out=grad_weight)


class Fp32Head:
    """The lm_head called with ids: the fp32 log-probs at them and the entropy, within the module's own call."""

    # a call of the module lets FSDP gather its weight in param_dtype and reduce its gradient over the shard group; the
    # weight read outside the call is the sharded fp32 parameter, whose gradient would skip that reduction
    @staticmethod
    def install(head) -> None:
        """Let the lm_head take ids and the temperature for Fp32HeadLogProbs; without ids it is the linear layer."""
        linear_forward = head.forward

        def forward(hidden_states, ids=None, temperature=1.0):
            if ids is None:
                return linear_forward(hidden_states)
            return Fp32HeadLogProbs.apply(hidden_states.to(head.weight.dtype), head.weight, ids, temperature)

        head.forward = forward

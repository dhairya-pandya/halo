"""Causal attention for heads wider than flash kernels take, as matmuls over chunks of queries: each chunk scores only
the keys it can see in fp32, the log-sum-exp is saved instead of the weights, and the backward recomputes each chunk's
scores from it. Each KV group's query heads stack on the row axis, so no KV copy is made."""

import torch

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype, wide_dtype

# fp32 scores one chunk holds; the backward holds two such buffers at a time.
CHUNK_SCORE_BYTES = 2**30
# Query rows per chunk are a multiple of this, so every chunk's GEMMs stay aligned.
CHUNK_ROW_MULTIPLE = 64


def resolve_chunk_rows(score_rows: int, kv_len: int) -> int:
    """Query positions per chunk: as many as keep ``score_rows`` (batch x heads) of fp32 scores against the whole row
    within :data:`CHUNK_SCORE_BYTES`, the whole row when it fits."""
    rows = CHUNK_SCORE_BYTES // (4 * score_rows * kv_len)
    rows = max(CHUNK_ROW_MULTIPLE, rows // CHUNK_ROW_MULTIPLE * CHUNK_ROW_MULTIPLE)
    return min(rows, kv_len)


def _chunk_scores(query: torch.Tensor, key: torch.Tensor, start: int, end: int, scaling: float) -> torch.Tensor:
    """fp32 ``[N, G, end - start, end]`` scores of queries ``start:end`` against keys ``0:end``, the keys after each
    query at ``-inf``."""
    batch_kv, group, _, dim = query.shape
    rows = end - start
    scores = bmm_fp32(query[:, :, start:end].reshape(batch_kv, group * rows, dim), key[:, :end].transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch_kv, group, rows, end)
    future = torch.ones(rows, rows, dtype=torch.bool, device=query.device).triu_(1)
    scores[..., start:end].masked_fill_(future, float("-inf"))
    return scores


class _ChunkedCausalAttention(torch.autograd.Function):
    """``query`` is ``[N, G, S, D]`` (N = batch x KV heads, G query heads per KV head), ``key`` and ``value``
    ``[N, S, D]``. The log-sum-exp and the key and value gradients are kept at fp32 or the inputs' width if wider."""

    @staticmethod
    def forward(ctx, query, key, value, scaling: float, chunk: int) -> torch.Tensor:
        batch_kv, group, length, dim = query.shape
        out = torch.empty_like(query)
        logsumexp = torch.empty(batch_kv, group, length, dtype=wide_dtype(query.dtype), device=query.device)
        with torch.autocast(query.device.type, enabled=False):
            for start in range(0, length, chunk):
                end = min(start + chunk, length)
                scores = _chunk_scores(query, key, start, end, scaling)
                chunk_lse = torch.logsumexp(scores, dim=-1)
                logsumexp[:, :, start:end] = chunk_lse
                weights = scores.sub_(chunk_lse.unsqueeze(-1)).exp_().to(query.dtype)
                del scores
                product = torch.bmm(weights.view(batch_kv, group * (end - start), end), value[:, :end])
                out[:, :, start:end] = product.view(batch_kv, group, end - start, dim)
        ctx.save_for_backward(query, key, value, logsumexp)
        ctx.scaling, ctx.chunk = scaling, chunk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, logsumexp = ctx.saved_tensors
        scaling, chunk = ctx.scaling, ctx.chunk
        batch_kv, group, length, dim = query.shape
        grad_out = grad_out.to(query.dtype).contiguous()
        grad_query = torch.empty_like(query) if ctx.needs_input_grad[0] else None
        accumulator = {"dtype": wide_dtype(key.dtype), "device": key.device}
        grad_key = torch.zeros(batch_kv, length, dim, **accumulator) if ctx.needs_input_grad[1] else None
        grad_value = torch.zeros(batch_kv, length, value.shape[-1], **accumulator) if ctx.needs_input_grad[2] else None
        with torch.autocast(query.device.type, enabled=False):
            for start in range(0, length, chunk):
                end = min(start + chunk, length)
                rows = group * (end - start)
                weights = _chunk_scores(query, key, start, end, scaling)
                weights.sub_(logsumexp[:, :, start:end].unsqueeze(-1)).exp_()
                grad_chunk = grad_out[:, :, start:end].reshape(batch_kv, rows, dim)
                if grad_value is not None:
                    grad_value[:, :end] += bmm_fp32(
                        weights.to(query.dtype).view(batch_kv, rows, end).transpose(1, 2), grad_chunk
                    )
                grad_scores = bmm_fp32(grad_chunk, value[:, :end].transpose(1, 2)).view(
                    batch_kv, group, end - start, end
                )
                # The softmax backward in fp32 over the chunk's whole rows: P * (dP - rowsum(P * dP)).
                grad_scores.mul_(weights)
                grad_scores.addcmul_(weights, grad_scores.sum(dim=-1, keepdim=True), value=-1)
                del weights
                if scaling != 1.0:
                    grad_scores.mul_(scaling)
                grad_scores = grad_scores.to(query.dtype).view(batch_kv, rows, end)
                if grad_query is not None:
                    product = bmm_fp32(grad_scores, key[:, :end])
                    grad_query[:, :, start:end] = product.view(batch_kv, group, end - start, dim)
                if grad_key is not None:
                    query_chunk = query[:, :, start:end].reshape(batch_kv, rows, dim)
                    grad_key[:, :end] += bmm_fp32(grad_scores.transpose(1, 2), query_chunk)
        grad_key = grad_key.to(key.dtype) if grad_key is not None else None
        grad_value = grad_value.to(value.dtype) if grad_value is not None else None
        return grad_query, grad_key, grad_value, None, None


def chunked_causal_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Causal attention of ``query`` ``[B, H, S, D]`` over ``key`` and ``value`` ``[B, H_kv, S, D]``, returned as
    ``[B, S, H, D]``, with fp32 scores and weights as mem-efficient SDPA keeps them."""
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    query, key, value = to_autocast_dtype(query, key, value)
    chunk = resolve_chunk_rows(batch * heads, length)
    out = _ChunkedCausalAttention.apply(
        query.reshape(batch * kv_heads, group, length, dim),
        key.reshape(batch * kv_heads, length, dim),
        value.reshape(batch * kv_heads, length, value.shape[-1]),
        scaling,
        chunk,
    )
    return out.view(batch, heads, length, dim).transpose(1, 2).contiguous()

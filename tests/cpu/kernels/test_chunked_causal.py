#!/usr/bin/env python
"""Chunked causal matmul attention (halo/models/attention/chunked_causal.py) against an fp64 reference: outputs and
all three gradients, for grouped query heads, any chunk size, a frozen input and a half-precision run."""

import pytest
import torch
import torch.nn.functional as F

from halo.models.attention import chunked_causal
from halo.models.attention.chunked_causal import chunked_causal_attention
from halo.models.attention.sdpa_flex_sliding import _matmul_global_attention


def _inputs(dtype, batch=2, heads=8, kv_heads=2, length=37, dim=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn(batch, heads, length, dim, generator=generator)
    key = torch.randn(batch, kv_heads, length, dim, generator=generator)
    value = torch.randn(batch, kv_heads, length, dim, generator=generator)
    grad = torch.randn(batch, length, heads, dim, generator=generator)
    return [t.to(dtype) for t in (query, key, value)], grad.to(dtype)


def _reference(query, key, value, scaling):
    """fp64 causal attention with each KV head repeated for its query group, as ``[B, S, H, D]``."""
    group = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(group, dim=1), value.repeat_interleave(group, dim=1)
    out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
    return out.transpose(1, 2)


def _matmul_path(query, key, value, scaling):
    return _matmul_global_attention(query, key, value, None, scaling, True)


def _run(fn, inputs, grad, scaling):
    leaves = [t.detach().clone().requires_grad_() for t in inputs]
    out = fn(*leaves, scaling)
    out.backward(grad.to(out.dtype))
    return out.detach(), [leaf.grad for leaf in leaves]


@pytest.mark.parametrize("chunk", [1, 5, 16, 37, 64])
@pytest.mark.parametrize("scaling", [1.0, 0.125])
def test_matches_fp64_reference(monkeypatch, chunk, scaling):
    monkeypatch.setattr(chunked_causal, "resolve_chunk_rows", lambda *_: chunk)
    inputs, grad = _inputs(torch.float32)
    out, grads = _run(chunked_causal_attention, inputs, grad, scaling)
    ref_out, ref_grads = _run(_reference, [t.double() for t in inputs], grad.double(), scaling)
    torch.testing.assert_close(out.double(), ref_out, rtol=1e-5, atol=1e-5)
    for name, got, want in zip(("query", "key", "value"), grads, ref_grads, strict=True):
        torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-4, msg=f"{name} grad")


def test_fp64_inputs_stay_fp64(monkeypatch):
    """fp64 inputs keep fp64 through the log-sum-exp and the gradient accumulators, so they match fp64 SDPA at fp64
    tolerance."""
    monkeypatch.setattr(chunked_causal, "resolve_chunk_rows", lambda *_: 8)
    inputs, grad = _inputs(torch.float64)
    out, grads = _run(chunked_causal_attention, inputs, grad, 0.125)
    ref_out, ref_grads = _run(_reference, inputs, grad, 0.125)
    torch.testing.assert_close(out, ref_out)
    for name, got, want in zip(("query", "key", "value"), grads, ref_grads, strict=True):
        assert got.dtype == torch.float64, name
        torch.testing.assert_close(got, want, msg=f"{name} grad")


def test_a_frozen_key_gets_no_gradient(monkeypatch):
    monkeypatch.setattr(chunked_causal, "resolve_chunk_rows", lambda *_: 8)
    (query, key, value), grad = _inputs(torch.float32)
    query.requires_grad_()
    value.requires_grad_()
    chunked_causal_attention(query, key, value, 1.0).backward(grad)
    assert key.grad is None
    assert query.grad is not None and value.grad is not None


def test_bf16_error_is_within_the_matmul_path_noise(monkeypatch):
    """With bf16 operands, no further from fp64 than the matmul path the global layers take within its budget."""
    monkeypatch.setattr(chunked_causal, "resolve_chunk_rows", lambda *_: 8)
    inputs, grad = _inputs(torch.bfloat16)
    out, grads = _run(chunked_causal_attention, inputs, grad, 1.0)
    floor_out, floor_grads = _run(_matmul_path, inputs, grad, 1.0)
    ref_out, ref_grads = _run(_reference, [t.double() for t in inputs], grad.double(), 1.0)

    def error(got, want):
        return (got.double() - want).abs().max().item()

    assert out.dtype == torch.bfloat16
    assert error(out, ref_out) <= 1.5 * error(floor_out, ref_out)
    for name, got, floor, want in zip(("query", "key", "value"), grads, floor_grads, ref_grads, strict=True):
        assert error(got, want) <= 1.5 * error(floor, want), f"{name} grad"


def test_chunk_rows_keep_the_scores_in_budget():
    rows = chunked_causal.resolve_chunk_rows(16, 32768)
    assert rows % chunked_causal.CHUNK_ROW_MULTIPLE == 0
    assert rows * 16 * 32768 * 4 <= chunked_causal.CHUNK_SCORE_BYTES
    assert chunked_causal.resolve_chunk_rows(16, 64) == 64, "a short row is one chunk"
    assert chunked_causal.resolve_chunk_rows(10**6, 10**6) == chunked_causal.CHUNK_ROW_MULTIPLE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

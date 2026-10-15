"""Stable attention interfaces; optional CUDA dependencies load on first use."""
from __future__ import annotations

from functools import lru_cache
import torch


@lru_cache(maxsize=1)
def _load_backend():
    from ._runtime import check_environment
    check_environment()
    from . import _cuda
    return _cuda


@lru_cache(maxsize=None)
def _check_device(device: torch.device) -> None:
    if device.type != "cuda":
        raise ValueError("FP8 QDQ attention requires CUDA BF16 inputs on an A100 (SM80)")
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError("qdq.flash_attn is qualified for A100 (SM80) only")


def flash_attn_func_fp8_qdq(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    qdq_mode="fa3",
):
    """BF16 (B,S,H,D) attention with internal FP8 QDQ and identity STE.

    Scales are positive scalar CUDA FP32 dequantization factors (amax / 448).
    This release fixes the recommended ``fa3`` logical K tile sizes.
    Default backward may use FP32 atomic accumulation. deterministic=True
    selects the fixed-order fallback (with different performance/rounding).
    Stabilizing running maxima
    are stop-gradient. Scales do not receive gradients. Returned attention-prob
    storage is empty; requesting auxiliary outputs returns (out, FP32 LSE, empty).
    No claim of bitwise Hopper equivalence is made.
    """

    _check_device(q.device)
    return _load_backend().flash_attn_func_fp8_qdq(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        query_scale=query_scale,
        key_scale=key_scale,
        value_scale=value_scale,
        qdq_mode=qdq_mode,
    )


def flash_attn_varlen_func_fp8_qdq(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    *,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    qdq_mode="fa3",
):
    """Packed (total_tokens,H,D) version of :func:`flash_attn_func_fp8_qdq`.

    Paged KV is deliberately rejected: this interface targets packed training.
    Empty sequences are supported. See the dense interface for STE semantics.
    """

    _check_device(q.device)
    return _load_backend().flash_attn_varlen_func_fp8_qdq(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        block_table,
        query_scale=query_scale,
        key_scale=key_scale,
        value_scale=value_scale,
        qdq_mode=qdq_mode,
    )

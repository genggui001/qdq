"""Ahead-of-time CUDA C++ backend: all sequence/packing sizes are runtime data."""
import math
import importlib
import torch
from . import _fp8_qdq_cuda as _cuda
from . import _fp8_qdq_sm80 as _native
from . import _fp8_qdq_sm80_d256 as _native_d256
from . import _fp8_qdq_sm80_d192 as _native_d192
from . import _fp8_qdq_sm80_dkv_batch as _native_dkv_batch
from . import _fp8_qdq_sm80_dkv as _native_dkv
from . import _fused
from ._build_config import FORWARD_CONFIG

_forward_extensions = {
    d: importlib.import_module(f"{__package__}._fp8_qdq_fwd_d{d}")
    for d in FORWARD_CONFIG
}

def _block_n(d, mode, local=False, softcap=False):
    if mode == "fast":
        return 128 if d <= 128 else 64
    if mode != "fa3":
        raise ValueError("qdq_mode must be 'fast' or 'fa3'")
    # FA3 2.8.3 Hopper, row-major V, non-paged KV, no split.
    if d <= 64:
        return 160
    if d <= 96:
        return 128
    if d <= 128:
        return 192 if local and softcap else 224
    if d <= 192:
        return 128 if local and softcap else 160
    return 64 if local else 128



class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, qs, ks, vs, cq, ck, slopes, config):
        sq, sk, maxq, maxk, batch, dropout, scale, causal, wl, wr, cap, mode, train, deterministic = config
        shapes = (q.shape, k.shape, v.shape)
        q, k, v = (x.contiguous().view(-1, x.shape[-2], x.shape[-1]) for x in (q, k, v))
        tq, hq, d = q.shape
        tk, hk, _ = k.shape
        ln = _block_n(d, mode, wl >= 0 or (wr >= 0 and not causal), cap > 0)
        integers = [maxq, maxk, batch, ln, wl, wr, hq if slopes is not None and slopes.ndim == 2 else 0, int(causal)]
        floats = [scale, dropout, cap]
        q8, k8, v8 = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        out = torch.empty_like(q)
        lse = torch.empty((hq, tq), device=q.device, dtype=torch.float32)
        t = dict(q=q8, k=k8, v=v8, qs=qs, ks=ks, vs=vs, out=out, lse=lse)
        if cq is not None:
            t.update(cq=cq, ck=ck)
        if slopes is not None:
            t['slopes'] = slopes
        if dropout:
            t['seed'] = torch.randint(0, 2**31, (), device=q.device, dtype=torch.int64)
        if train:
            t['out32'] = torch.empty_like(q, dtype=torch.float32)
            t['history'] = torch.empty(((maxk + ln - 1) // ln, hq, tq), device=q.device, dtype=torch.float32)
        valid = torch.empty((), device=q.device, dtype=torch.bool)
        _cuda.run('quantize', dict(t, q_input=q, k_input=k, v_input=v, valid=valid), integers, floats)
        torch._assert_async(valid, 'Invalid FP8 scale, cu_seqlens or max_seqlen')
        basic = dropout == 0 and wl == -1 and wr == (0 if causal else -1) and cap == 0 and slopes is None
        # Existing kernels already use runtime lengths and remain the qualified
        # fast forward paths. Switching between AOT kernels never compiles code.
        native = basic and d == 128 and maxq >= 1024
        native256 = (basic and d == 256 and 1024 <= maxq <= 64 * 65535 and maxk >= 1024
                     and (tq // 64) * hq >= 2 * torch.cuda.get_device_properties(q.device).multi_processor_count)
        # Native heads-first grid uses CUDA grid.y for query tiles.
        # Preserve arbitrary runtime max lengths with the existing generic grid.x fallback.
        native192 = basic and d == 192 and maxq <= 64 * 65535
        extra = FORWARD_CONFIG.get(d)
        if tq and basic and extra and maxq <= extra[0] * 65535:
            _forward_extensions[d].forward(
                q8, k8, v8, qs, ks, vs, cq, ck, out, t.get('out32', out), lse,
                t.get('history', lse), batch, maxq, maxk, scale, causal, train, extra[0])
        elif tq and (native or native256 or native192):
            backend = _native if native else (_native_d192 if native192 else _native_d256)
            backend.forward(q8, k8, v8, qs, ks, vs, cq, ck, out, t.get('out32', out), lse,
                            t.get('history', lse), batch, maxq, maxk, scale, causal, train, 128 if native else 64)
        else:
            _cuda.run('forward', t, integers, floats)
        if train:
            ctx.keys = tuple(t)
            ctx.save_for_backward(*(t[key] for key in ctx.keys))
            ctx.integers, ctx.floats, ctx.shapes = integers, floats, shapes
            ctx.fused = _fused.select(d, maxq, maxk) if basic and not deterministic else None
            ctx.native_dkv = ctx.fused is None and basic and causal and d == 128 and hq >= 8 and maxq >= 4096 and maxk >= 2048 and tq > 0 and tk > 0
        ctx.mark_non_differentiable(lse)
        return out.view(shapes[0]), lse

    @staticmethod
    def backward(ctx, dout, _dlse):
        t = dict(zip(ctx.keys, ctx.saved_tensors))
        q, k = t['q'], t['k']
        tq, hq, d = q.shape
        tk, hk, _ = k.shape
        t.update(dout=dout.contiguous().view_as(q), dq=torch.empty_like(q), dk=torch.empty_like(k),
                 dv=torch.empty_like(k), dkp=torch.empty((tk, hq, d), device=q.device, dtype=torch.float32),
                 dvp=torch.empty((tk, hq, d), device=q.device, dtype=torch.float32),
                 delta=torch.empty((tq, hq), device=q.device, dtype=torch.float32))
        integers, floats = ctx.integers, ctx.floats
        with torch.cuda.device(q.device):
            if ctx.fused is not None:
                _fused.backward(ctx.fused, t, integers, floats)
                _cuda.run('reduce', t, integers, floats)
            elif ctx.native_dkv and t['dout'].data_ptr() % 16 == 0:
                t['metadata'] = torch.empty((hq, tq, 2), device=q.device, dtype=torch.float32)
                _cuda.run('delta', t, integers, floats)
                _cuda.run('dq', t, integers, floats)
                maxq, maxk, batch = integers[:3]
                head_first = not (maxq >= 32768 and maxk >= 32768)
                if ((maxk + 223) // 224) * 4 > 65535:
                    head_first = False
                if batch == 1 and floats[0] == 128 ** -0.5:
                    _native_dkv.backward_dkv(q, k, t['v'], t['dout'], t['qs'], t['ks'], t['vs'],
                        t['metadata'], t['history'], t['dkp'], t['dvp'], head_first)
                else:
                    _native_dkv_batch.backward_dkv(q, k, t['v'], t['dout'], t['qs'], t['ks'], t['vs'],
                        t['metadata'], t['history'], t['dkp'], t['dvp'], t.get('cq'), t.get('ck'),
                        batch, maxq, maxk, floats[0], head_first)
                _cuda.run('reduce', t, integers, floats)
            else:
                _cuda.run('backward', t, integers, floats)
        return (t['dq'].view(ctx.shapes[0]), t['dk'].view(ctx.shapes[1]),
                t['dv'].view(ctx.shapes[2]), *([None] * 7))

def _call(
    q,
    k,
    v,
    query_scale,
    key_scale,
    value_scale,
    cq,
    ck,
    maxq,
    maxk,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    softcap,
    alibi_slopes,
    deterministic,
    return_attn_probs,
    qdq_mode,
):
    if qdq_mode != "fa3":
        raise ValueError("The recommended release supports qdq_mode='fa3' only")
    varlen = cq is not None
    rank = 3 if varlen else 4
    if any(x.ndim != rank for x in (q, k, v)):
        raise ValueError(f"Q, K and V must have rank {rank}")
    if any(
        x.dtype != torch.bfloat16 or not x.is_cuda or x.device != q.device
        for x in (q, k, v)
    ):
        raise ValueError("Q, K and V must be BF16 tensors on the same CUDA device")
    if k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("K/V shapes and Q/K/V head dimensions must match")
    hq, d = q.shape[-2:]
    hk = k.shape[-2]
    if not (0 < d <= 256 and hk > 0 and hq > 0 and hq % hk == 0):
        raise ValueError(
            "Require head dimension 1..256 and Q heads divisible by KV heads"
        )
    scales = (query_scale, key_scale, value_scale)
    for s in scales:
        if (
            not isinstance(s, torch.Tensor)
            or s.dtype != torch.float32
            or s.numel() != 1
            or s.device != q.device
        ):
            raise ValueError(
                "Each scale must be a scalar FP32 tensor on the QKV device"
            )
    # Value checks are fused into quantization; an asynchronous assertion follows it.
    if not 0 <= dropout_p < 1 or not math.isfinite(float(softcap)) or softcap < 0:
        raise ValueError("Require 0 <= dropout_p < 1 and finite softcap >= 0")
    scale = d**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    if len(window_size) != 2 or any(
        not isinstance(x, int) or x < -1 for x in window_size
    ):
        raise ValueError("window_size must contain two integers >= -1")
    wl, wr = window_size
    if causal:
        wr = 0
    if varlen:
        if any(
            x.dtype != torch.int32
            or x.device != q.device
            or x.ndim != 1
            or not x.is_contiguous()
            for x in (cq, ck)
        ):
            raise ValueError("cu_seqlens must be contiguous CUDA int32 vectors")
        if cq.numel() != ck.numel() or cq.numel() < 2:
            raise ValueError("cu_seqlens must describe the same nonempty batch")
        batch, sq, sk = cq.numel() - 1, 0, 0
        if (
            not isinstance(maxq, int)
            or not isinstance(maxk, int)
            or min(maxq, maxk) < 0
        ):
            raise ValueError("max_seqlen values must be nonnegative Python integers")
    else:
        if q.shape[0] != k.shape[0] or q.shape[0] == 0:
            raise ValueError("Q/K/V must have the same positive batch size")
        batch, sq, sk = q.shape[0], q.shape[1], k.shape[1]
        maxq, maxk = sq, sk
    if alibi_slopes is not None:
        if (
            alibi_slopes.shape not in ((hq,), (batch, hq))
            or alibi_slopes.dtype != torch.float32
            or alibi_slopes.device != q.device
        ):
            raise ValueError(
                "alibi_slopes must be FP32 with shape (heads,) or (batch, heads)"
            )
        if alibi_slopes.requires_grad:
            raise ValueError("Gradients for alibi_slopes are not supported")
        alibi_slopes = alibi_slopes.contiguous()
    _block_n(d, qdq_mode)
    train = torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v))
    config = (
        sq,
        sk,
        maxq,
        maxk,
        batch,
        float(dropout_p),
        scale,
        bool(causal),
        wl,
        wr,
        float(softcap),
        qdq_mode,
        train,
        bool(deterministic or torch.are_deterministic_algorithms_enabled()),
    )
    with torch.cuda.device(q.device):
        out, lse2 = _Attention.apply(
            q, k, v, *(s.detach() for s in scales), cq, ck, alibi_slopes, config
        )
    if not return_attn_probs:
        return out
    lse = lse2 * math.log(2)
    if not varlen:
        lse = lse.view(hq, batch, sq).permute(1, 0, 2).contiguous()
    return out, lse, torch.empty(0, device=q.device, dtype=q.dtype)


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
    return _call(
        q,
        k,
        v,
        query_scale,
        key_scale,
        value_scale,
        None,
        None,
        0,
        0,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        qdq_mode,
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
    if block_table is not None:
        raise NotImplementedError(
            "FP8 QDQ training does not support paged KV/block_table"
        )
    return _call(
        q,
        k,
        v,
        query_scale,
        key_scale,
        value_scale,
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
        qdq_mode,
    )



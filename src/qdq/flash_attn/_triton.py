"""SM80 FP8 E4M3 attention emulation with identity-STE training.

The public inputs/outputs are BF16. E4M3 values are carried losslessly in BF16
for tensor-core GEMMs; accumulators and online-softmax statistics are FP32.
Optional SM80 CUDA extensions accelerate D=128 and qualified D=256 shapes;
Triton remains the fallback. Backward uses the split dQ/dKV kernels.
"""

import math
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# Native extensions are built explicitly with QDQ_BUILD_FLASH_ATTN=1.
try:
    from qdq.flash_attn import _fp8_qdq_sm80 as _native
except ImportError:
    _native = None
try:
    from qdq.flash_attn import _fp8_qdq_sm80_d256 as _native_d256
except ImportError:
    _native_d256 = None
# Separate optional backward build; an unavailable extension keeps Triton.
try:
    from qdq.flash_attn import _fp8_qdq_sm80_dkv as _native_dkv
except ImportError:
    _native_dkv = None

try:
    from qdq.flash_attn import _fp8_qdq_sm80_dkv_batch as _native_dkv_batch
except ImportError:
    _native_dkv_batch = None
_BACKEND = os.environ.get("FLASH_ATTN_FP8_QDQ_BACKEND", "auto")


def _use_native(q, d, mode, dropout, wl, wr, cap, slopes, causal, maxq):
    if _BACKEND not in ("auto", "triton", "cuda"):
        raise ValueError("FLASH_ATTN_FP8_QDQ_BACKEND must be auto, triton or cuda")
    eligible = (
        _native is not None
        and d == 128
        and mode == "fa3"
        and dropout == 0
        and wl == -1
        and (wr == -1 or (causal and wr == 0))
        and cap == 0
        and slopes is None
        and torch.cuda.get_device_capability(q.device) == (8, 0)
    )
    if _BACKEND == "cuda" and not eligible:
        raise ValueError(
            "CUDA QDQ requires the compiled SM80 extension, D=128, fa3 mode, no dropout/window/softcap/ALiBi"
        )
    # Head-first scheduling makes the native pipeline profitable from 1K rows.
    return eligible and (_BACKEND == "cuda" or (_BACKEND == "auto" and maxq >= 1024))


def _use_native_d256(q, d, mode, dropout, wl, wr, cap, slopes, causal, maxq, maxk):
    # This gate preserves the existing forced-CUDA (D128) contract. Small
    # shapes need the Triton path to avoid the native pipeline's launch cost.
    return (
        _BACKEND == "auto"
        and _native_d256 is not None
        and d == 256 and mode == "fa3"
        and dropout == 0 and wl == -1 and wr == (0 if causal else -1)
        and cap == 0 and slopes is None
        and maxq >= 1024 and maxk >= 1024
        and torch.cuda.get_device_capability(q.device) == (8, 0)
        and (q.shape[0] // 64) * q.shape[1]
        >= 2 * torch.cuda.get_device_properties(q.device).multi_processor_count
    )


@triton.jit
def _e4m3(x, PROBABILITY: tl.constexpr = False):
    """Saturating nearest-even FP32 -> E4M3 -> FP32, including subnormals."""
    a = x if PROBABILITY else tl.minimum(tl.abs(x), 448.0)
    bits = a.to(tl.int32, bitcast=True)
    rounded = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -0x100000
    normal = rounded.to(tl.float32, bitcast=True)
    if not PROBABILITY:
        normal = tl.minimum(normal, 448.0)
    subnormal = libdevice.nearbyint(a * 512.0) * (1.0 / 512.0)
    value = tl.where(a < 0.015625, subnormal, normal)
    if PROBABILITY:
        return value
    sign = x.to(tl.int32, bitcast=True) & -0x80000000
    value = (value.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    return tl.where(x != x, x, value)


@triton.jit
def _e4m3_probability_exp2(x):
    """E4M3 QDQ for exp2 outputs only; not a signed QKV converter."""
    bits = x.to(tl.int32, bitcast=True)
    rounded = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -0x100000
    normal = rounded.to(tl.float32, bitcast=True)
    # At 2^14 the FP32 ULP is 2^-9, the E4M3 subnormal step.
    # Explicit RN preserves both rounding operations instead of cancelling them.
    subnormal = tl.inline_asm_elementwise(
        asm="{ .reg .f32 t; add.rn.f32 t,$1,0f46800000; sub.rn.f32 $0,t,0f46800000; }",
        constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1,
    )
    return tl.where(x < 0.015625, subnormal, normal)


@triton.jit
def _quantize(
    Q,
    K,
    V,
    Q8,
    K8,
    V8,
    QS,
    KS,
    VS,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    BLOCK: tl.constexpr,
    VALID=None,
    CQ=None,
    CK=None,
    BATCH: tl.constexpr = 0,
    TQ: tl.constexpr = 0,
    TK: tl.constexpr = 0,
    MAXQ: tl.constexpr = 0,
    MAXK: tl.constexpr = 0,
    CHECK: tl.constexpr = False,
    COMPACT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if COMPACT:
        # Give Q, K and V only as many CTAs as they need. A shared maximum
        # wastes most K/V CTAs for GQA, even though all their loads are masked.
        nq = triton.cdiv(NQ, BLOCK)
        nk = triton.cdiv(NK, BLOCK)
        which = tl.where(pid < nq, 0, tl.where(pid < nq + nk, 1, 2))
        offset = tl.where(
            which == 0, pid, tl.where(which == 1, pid - nq, pid - nq - nk)
        ) * BLOCK
        # The first CTA can belong to K/V when Q is empty. Validation must
        # still run once, including the dummy CTA for three empty tensors.
        check_block = pid == 0
    else:
        which = tl.program_id(1)
        offset = pid * BLOCK
        check_block = (which == 0) & (pid == 0)
    i = offset + tl.arange(0, BLOCK)
    if CHECK:
        if check_block:
            sq, sk, sv = tl.load(QS), tl.load(KS), tl.load(VS)
            valid = (sq > 0) & (sk > 0) & (sv > 0)
            valid &= (sq < float("inf")) & (sk < float("inf")) & (sv < float("inf"))
            if BATCH > 0:
                b = tl.arange(0, triton.next_power_of_2(BATCH))
                qstart = tl.load(CQ + b, b < BATCH, 0)
                qend = tl.load(CQ + b + 1, b < BATCH, 0)
                kstart = tl.load(CK + b, b < BATCH, 0)
                kend = tl.load(CK + b + 1, b < BATCH, 0)
                ok = (qend >= qstart) & (qend - qstart <= MAXQ)
                ok &= (kend >= kstart) & (kend - kstart <= MAXK)
                valid &= tl.sum(((b < BATCH) & ~ok).to(tl.int32), 0) == 0
                valid &= (tl.load(CQ) == 0) & (tl.load(CQ + BATCH) == TQ)
                valid &= (tl.load(CK) == 0) & (tl.load(CK + BATCH) == TK)
            tl.store(VALID, valid)
    if which == 0:
        x = tl.load(Q + i, i < NQ, 0).to(tl.float32)
        y = _e4m3(libdevice.div_rn(x, tl.load(QS)))
        tl.store(Q8 + i, y, i < NQ)
    elif which == 1:
        x = tl.load(K + i, i < NK, 0).to(tl.float32)
        y = _e4m3(libdevice.div_rn(x, tl.load(KS)))
        tl.store(K8 + i, y, i < NK)
    else:
        x = tl.load(V + i, i < NK, 0).to(tl.float32)
        y = _e4m3(libdevice.div_rn(x, tl.load(VS)))
        tl.store(V8 + i, y, i < NK)


@triton.jit
def _lengths(CQ, CK, b, SQ: tl.constexpr, SK: tl.constexpr, VARLEN: tl.constexpr):
    if VARLEN:
        qs = tl.load(CQ + b)
        ks = tl.load(CK + b)
        qn = tl.load(CQ + b + 1) - qs
        kn = tl.load(CK + b + 1) - ks
    else:
        qs, ks, qn, kn = b * SQ, b * SK, SQ, SK
    return qs, ks, qn, kn


@triton.jit
def _scores(
    qk,
    m,
    n,
    qn,
    kn,
    alpha,
    slope,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
):
    raw = qk * alpha
    if SOFTCAP > 0:
        t = 2.0 / (1.0 + tl.exp(2.0 * (-raw / SOFTCAP))) - 1.0
        raw = SOFTCAP * t
        derivative = 1.0 - t * t
    else:
        derivative = tl.full(qk.shape, 1.0, tl.float32)
    center = m[:, None] + kn - qn
    if ALIBI:
        raw -= slope * tl.abs(center - n[None, :])
    valid = (m[:, None] < qn) & (n[None, :] < kn)
    if CAUSAL:
        valid = valid & (n[None, :] <= center)
    if WL >= 0:
        valid = valid & (n[None, :] >= center - WL)
    if WR >= 0:
        valid = valid & (n[None, :] <= center + WR)
    return tl.where(valid, raw * 1.4426950408889634, -float("inf")), derivative


@triton.jit
def _keep(seed, m, n, h, TQ: tl.constexpr, MAXK: tl.constexpr, DROPOUT: tl.constexpr):
    if DROPOUT > 0:
        offset = ((h * TQ + m[:, None]) * MAXK + n[None, :]).to(tl.uint32)
        return tl.rand(seed, offset) >= DROPOUT
    return tl.full((m.shape[0], n.shape[0]), True, tl.int1)


@triton.jit
def _fwd(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    OUT,
    O32,
    L2,
    HIST,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    TRAIN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
):
    start_m, h, b = tl.program_id(0) * BM, tl.program_id(1), tl.program_id(2)
    qs, ks, qn, kn = _lengths(CQ, CK, b, SQ, SK, VARLEN)
    if start_m >= qn:
        return
    m = start_m + tl.arange(0, BM)
    n0 = tl.arange(0, BN)
    d = tl.arange(0, BD)
    kh = h // (HQ // HK)
    q = tl.load(
        Q + ((qs + m[:, None]) * HQ + h) * D + d[None, :],
        (m[:, None] < qn) & (d[None, :] < D),
        0,
    )
    alpha = tl.load(QS) * tl.load(KS) * SCALE
    vs = tl.load(VS)
    slope = tl.load(SLOPES + b * SLOPE_BATCH + h) if ALIBI else 0.0
    seed = tl.load(SEED) if DROPOUT > 0 else 0
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, BD), 0.0, tl.float32)
    end = kn
    if CAUSAL:
        end = tl.minimum(end, tl.maximum(0, start_m + BM + kn - qn))
    for tile in range(tl.cdiv(end, LN) - 1, -1, -1):
        new_max = maximum
        if BN < LN:
            # A large logical FP8 tile need not fit simultaneously in SM80 SRAM.
            # Determine ONE maximum for the whole logical tile before rounding P.
            for sub in range(tl.cdiv(LN, BN)):
                local_n = sub * BN + n0
                n = tile * LN + local_n
                k = tl.load(
                    K + ((ks + n[None, :]) * HK + kh) * D + d[:, None],
                    (n[None, :] < kn) & (local_n[None, :] < LN) & (d[:, None] < D),
                    0,
                )
                score, _ = _scores(
                    tl.dot(q, k),
                    m,
                    n,
                    qn,
                    kn,
                    alpha,
                    slope,
                    CAUSAL,
                    WL,
                    WR,
                    SOFTCAP,
                    ALIBI,
                )
                score = tl.where(local_n[None, :] < LN, score, -float("inf"))
                new_max = tl.maximum(new_max, tl.max(score, 1))
        else:
            n = tile * LN + n0
            k = tl.load(
                K + ((ks + n[None, :]) * HK + kh) * D + d[:, None],
                (n[None, :] < kn) & (n0[None, :] < LN) & (d[:, None] < D),
                0,
            )
            scores, _ = _scores(
                tl.dot(q, k), m, n, qn, kn, alpha, slope, CAUSAL, WL, WR, SOFTCAP, ALIBI
            )
            scores = tl.where(n0[None, :] < LN, scores, -float("inf"))
            new_max = tl.maximum(new_max, tl.max(scores, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        rescale = tl.exp2(maximum - safe_max)
        denominator *= rescale
        acc *= rescale[:, None]
        for sub in range(tl.cdiv(LN, BN)):
            local_n = sub * BN + n0
            n = tile * LN + local_n
            if BN < LN:
                k = tl.load(
                    K + ((ks + n[None, :]) * HK + kh) * D + d[:, None],
                    (n[None, :] < kn) & (local_n[None, :] < LN) & (d[:, None] < D),
                    0,
                )
                scores, _ = _scores(
                    tl.dot(q, k),
                    m,
                    n,
                    qn,
                    kn,
                    alpha,
                    slope,
                    CAUSAL,
                    WL,
                    WR,
                    SOFTCAP,
                    ALIBI,
                )
                scores = tl.where(local_n[None, :] < LN, scores, -float("inf"))
            p = tl.exp2(scores - safe_max[:, None] + 8.0)
            denominator += tl.sum(p, 1)
            pq = _e4m3(p, True)
            keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
            pq = tl.where(keep, pq, 0.0).to(tl.bfloat16)
            v = tl.load(
                V + ((ks + n[:, None]) * HK + kh) * D + d[None, :],
                (n[:, None] < kn) & (local_n[:, None] < LN) & (d[None, :] < D),
                0,
            )
            acc = tl.dot(pq, v, acc)
        maximum = new_max
        if TRAIN:
            tl.store(HIST + (tile * HQ + h) * TQ + qs + m, new_max, m < qn)
    inv = tl.where(denominator > 0, 1.0 / denominator, 0.0)
    out = acc * (inv * vs / (1.0 - DROPOUT))[:, None]
    op = ((qs + m[:, None]) * HQ + h) * D + d[None, :]
    tl.store(OUT + op, out, (m[:, None] < qn) & (d[None, :] < D))
    if TRAIN:
        tl.store(O32 + op, out, (m[:, None] < qn) & (d[None, :] < D))
    lse2 = tl.where(
        denominator > 0, maximum + tl.log2(denominator) - 8.0, -float("inf")
    )
    tl.store(L2 + h * TQ + qs + m, lse2, m < qn)


@triton.jit
def _delta(
    OUT,
    DO,
    DELTA,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BM: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    ptr = m[:, None] * D + d[None, :]
    o = tl.load(OUT + ptr, (m[:, None] < T * H) & (d[None, :] < D), 0)
    do = tl.load(DO + ptr, (m[:, None] < T * H) & (d[None, :] < D), 0).to(tl.float32)
    tl.store(DELTA + m, tl.sum(o * do, 1), m < T * H)


@triton.jit
def _bwd_dq(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    DO,
    L2,
    DELTA,
    DQ,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
):
    if HEAD_FIRST:
        # Reverse query tiles to issue the longest causal work first.
        start_m = (tl.num_programs(1) - 1 - tl.program_id(1)) * BM
        h, b = tl.program_id(0), tl.program_id(2)
    else:
        start_m, h, b = tl.program_id(0) * BM, tl.program_id(1), tl.program_id(2)
    qs, ks, qn, kn = _lengths(CQ, CK, b, SQ, SK, VARLEN)
    if start_m >= qn:
        return
    m, n0, d = start_m + tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BD)
    kh = h // (HQ // HK)
    qp = ((qs + m[:, None]) * HQ + h) * D + d[None, :]
    q = tl.load(Q + qp, (m[:, None] < qn) & (d[None, :] < D), 0)
    do = tl.load(DO + qp, (m[:, None] < qn) & (d[None, :] < D), 0)
    lse = tl.load(L2 + h * TQ + qs + m, m < qn, float("inf"))
    lse = tl.where(lse == -float("inf"), float("inf"), lse)
    delta = tl.load(DELTA + (qs + m) * HQ + h, m < qn, 0)
    alpha = tl.load(QS) * tl.load(KS) * SCALE
    vs = tl.load(VS)
    slope = tl.load(SLOPES + b * SLOPE_BATCH + h) if ALIBI else 0.0
    seed = tl.load(SEED) if DROPOUT > 0 else 0
    dq = tl.full((BM, BD), 0.0, tl.float32)
    end = kn
    if CAUSAL:
        end = tl.minimum(end, tl.maximum(0, start_m + BM + kn - qn))
    for tile in range(tl.cdiv(end, LN) - 1, -1, -1):
        n = tile * LN + n0
        ptr = ((ks + n[:, None]) * HK + kh) * D + d[None, :]
        mask = (n[:, None] < kn) & (n0[:, None] < LN) & (d[None, :] < D)
        k, v = tl.load(K + ptr, mask, 0), tl.load(V + ptr, mask, 0)
        scores, deriv = _scores(
            tl.dot(q, tl.trans(k)),
            m,
            n,
            qn,
            kn,
            alpha,
            slope,
            CAUSAL,
            WL,
            WR,
            SOFTCAP,
            ALIBI,
        )
        scores = tl.where(n0[None, :] < LN, scores, -float("inf"))
        p = tl.exp2(scores - lse[:, None])
        dp = tl.dot(do, tl.trans(v)) * vs
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
        ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
        dq = tl.dot(ds, k, dq)
    dq *= SCALE * tl.load(KS)
    tl.store(DQ + qp, dq, (m[:, None] < qn) & (d[None, :] < D))


@triton.jit
def _bwd_dq_phased(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    DO,
    L2,
    DELTA,
    DQ,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
):
    # The compiler wrapper selects this body only for its measured SM80 scope.
    # Keep the unconfigured/original JIT independent of this specialization.
    tl.static_assert(D == 128 and BM == 64 and BN == 64 and LN == 64)
    tl.static_assert(CAUSAL and WL == -1 and WR == 0 and SOFTCAP == 0 and not ALIBI and DROPOUT == 0)
    if HEAD_FIRST:
        # Reverse query tiles to issue the longest causal work first.
        start_m = (tl.num_programs(1) - 1 - tl.program_id(1)) * BM
        h, b = tl.program_id(0), tl.program_id(2)
    else:
        start_m, h, b = tl.program_id(0) * BM, tl.program_id(1), tl.program_id(2)
    qs, ks, qn, kn = _lengths(CQ, CK, b, SQ, SK, VARLEN)
    if start_m >= qn:
        return
    m, n0, d = start_m + tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BD)
    kh = h // (HQ // HK)
    qp = ((qs + m[:, None]) * HQ + h) * D + d[None, :]
    q = tl.load(Q + qp, (m[:, None] < qn) & (d[None, :] < D), 0)
    do = tl.load(DO + qp, (m[:, None] < qn) & (d[None, :] < D), 0)
    lse = tl.load(L2 + h * TQ + qs + m, m < qn, float("inf"))
    lse = tl.where(lse == -float("inf"), float("inf"), lse)
    delta = tl.load(DELTA + (qs + m) * HQ + h, m < qn, 0)
    alpha = tl.load(QS) * tl.load(KS) * SCALE
    vs = tl.load(VS)
    slope = tl.load(SLOPES + b * SLOPE_BATCH + h) if ALIBI else 0.0
    seed = tl.load(SEED) if DROPOUT > 0 else 0
    dq = tl.full((BM, BD), 0.0, tl.float32)
    end = kn
    if CAUSAL:
        end = tl.minimum(end, tl.maximum(0, start_m + BM + kn - qn))
    # Preserve descending logical-tile order and a single FP32 dQ accumulator.
    interior = tl.maximum(0, tl.minimum((start_m + kn - qn + 1) // LN, kn // LN))
    for tile in range(tl.cdiv(end, LN) - 1, interior - 1, -1):
        n = tile * LN + n0
        ptr = ((ks + n[:, None]) * HK + kh) * D + d[None, :]
        mask = (n[:, None] < kn) & (n0[:, None] < LN) & (d[None, :] < D)
        k, v = tl.load(K + ptr, mask, 0), tl.load(V + ptr, mask, 0)
        scores, deriv = _scores(
            tl.dot(q, tl.trans(k)),
            m,
            n,
            qn,
            kn,
            alpha,
            slope,
            CAUSAL,
            WL,
            WR,
            SOFTCAP,
            ALIBI,
        )
        scores = tl.where(n0[None, :] < LN, scores, -float("inf"))
        p = tl.exp2(scores - lse[:, None])
        dp = tl.dot(do, tl.trans(v)) * vs
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
        ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
        dq = tl.dot(ds, k, dq)
    for tile in range(interior - 1, -1, -1):
        n = tile * LN + n0
        ptr = ((ks + n[:, None]) * HK + kh) * D + d[None, :]
        mask = d[None, :] < D
        k, v = tl.load(K + ptr, mask, 0), tl.load(V + ptr, mask, 0)
        raw = tl.dot(q, tl.trans(k)) * alpha
        scores = tl.where(m[:, None] < qn, raw * 1.4426950408889634, -float("inf"))
        deriv = tl.full((BM, BN), 1.0, tl.float32)
        p = tl.exp2(scores - lse[:, None])
        dp = tl.dot(do, tl.trans(v)) * vs
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
        ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
        dq = tl.dot(ds, k, dq)
    dq *= SCALE * tl.load(KS)
    tl.store(DQ + qp, dq, (m[:, None] < qn) & (d[None, :] < D))


@triton.jit
def _bwd_dkv(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    DO,
    L2,
    HIST,
    DELTA,
    DK,
    DV,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
    TAIL_TILE: tl.constexpr = False,
    PACKED_TAIL: tl.constexpr = False,
    KQ_LAYOUT: tl.constexpr = False,
):
    idx = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
    if PACKED_TAIL:
        tl.static_assert(BN == 64 and LN % BN == 32 and not TAIL_TILE)
        pair = idx // (2 * (LN // BN) + 1)
        block = idx % (2 * (LN // BN) + 1)
        packed = block == 2 * (LN // BN)
        tile = pair * 2 + tl.where(packed, 0, block // (LN // BN))
        offset = tl.where(packed, LN - 32, (block % (LN // BN)) * BN)
    elif TAIL_TILE:
        # The launch grid still has four physical CTAs per logical K=224 tile.
        # Only its last CTA uses BN=32; it starts at column 192.
        tl.static_assert(LN == 224 and BN == 32)
        tile, sub = idx // 4, 6
    else:
        tile = idx // tl.cdiv(LN, BN)
        sub = idx % tl.cdiv(LN, BN)
    h = tl.program_id(0) if HEAD_FIRST else tl.program_id(1)
    b = tl.program_id(2)
    qs, ks, qn, kn = _lengths(CQ, CK, b, SQ, SK, VARLEN)
    if PACKED_TAIL:
        col = tl.arange(0, BN)
        n0 = offset + tl.where(packed, col % 32, col)
        n = tile * LN + n0 + tl.where(packed & (col >= 32), LN, 0)
    else:
        n0 = sub * BN + tl.arange(0, BN)
        n = tile * LN + n0
        offset = sub * BN
    d = tl.arange(0, BD)
    kh = h // (HQ // HK)
    kp = ((ks + n[:, None]) * HK + kh) * D + d[None, :]
    km = (n[:, None] < kn) & (n0[:, None] < LN) & (d[None, :] < D)
    k, v = tl.load(K + kp, km, 0), tl.load(V + kp, km, 0)
    alpha = tl.load(QS) * tl.load(KS) * SCALE
    vs = tl.load(VS)
    slope = tl.load(SLOPES + b * SLOPE_BATCH + h) if ALIBI else 0.0
    seed = tl.load(SEED) if DROPOUT > 0 else 0
    dk, dv = tl.full((BN, BD), 0.0, tl.float32), tl.full((BN, BD), 0.0, tl.float32)
    # Hoist the causal bound out of the loop so Triton can pipeline Q/dO loads.
    first_m = tl.maximum(0, tile * LN + offset + qn - kn) // BM * BM if CAUSAL else 0
    for start_m in range(first_m, qn, BM):
        m = start_m + tl.arange(0, BM)
        qp = ((qs + m[:, None]) * HQ + h) * D + d[None, :]
        qm = (m[:, None] < qn) & (d[None, :] < D)
        q, do = tl.load(Q + qp, qm, 0), tl.load(DO + qp, qm, 0)
        lse = tl.load(L2 + h * TQ + qs + m, m < qn, float("inf"))
        lse = tl.where(lse == -float("inf"), float("inf"), lse)
        delta = tl.load(DELTA + (qs + m) * HQ + h, m < qn, 0)
        scores, deriv = _scores(
            tl.trans(tl.dot(k, tl.trans(q))) if KQ_LAYOUT else tl.dot(q, tl.trans(k)),
            m,
            n,
            qn,
            kn,
            alpha,
            slope,
            CAUSAL,
            WL,
            WR,
            SOFTCAP,
            ALIBI,
        )
        scores = tl.where(n0[None, :] < LN, scores, -float("inf"))
        # Shorten score lifetimes on the qualified long-varlen path.
        # Keep the original exponentials and all rounding operations.
        if KQ_LAYOUT:
            history_valid = (m < qn) & (tile * LN < kn)
            if CAUSAL:
                history_valid &= tile * LN <= m + kn - qn
            maximum = tl.load(
                HIST + (tile * HQ + h) * TQ + qs + m,
                history_valid,
                -float("inf"),
            )
            # Keep -Inf for the factor: a fully masked row must reconstruct
            # zero even when a finite, strongly negative LSE makes exp2(-LSE) overflow.
            safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
            if PACKED_TAIL:
                if packed:
                    right_valid = (m < qn) & ((tile + 1) * LN < kn)
                    if CAUSAL:
                        # Earlier rows can precede the right logical tile. Its
                        # forward history is unwritten, and its probabilities are 0.
                        right_valid &= (tile + 1) * LN <= m + kn - qn
                    right_max = tl.load(
                        HIST + ((tile + 1) * HQ + h) * TQ + qs + m,
                        right_valid,
                        -float("inf"),
                    )
                    right_safe = tl.where(right_max == -float("inf"), 0.0, right_max)
                else:
                    right_max = maximum
                    right_safe = safe_max
                per_column_max = tl.where(col[None, :] < 32, safe_max[:, None], right_safe[:, None])
                factor_max = tl.where(col[None, :] < 32, maximum[:, None], right_max[:, None])
                u = tl.exp2(scores - per_column_max + 8.0)
                factor = tl.exp2(factor_max - lse[:, None] - 8.0)
            else:
                u = tl.exp2(scores - safe_max[:, None] + 8.0)
                factor = tl.exp2(maximum - lse - 8.0)[:, None]
        p = tl.exp2(scores - lse[:, None])
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        if D == 128:
            dp = (
                tl.trans(tl.dot(v, tl.trans(do)))
                if KQ_LAYOUT else tl.dot(do, tl.trans(v))
            ) * vs
            dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
            ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
            dk = tl.dot(tl.trans(ds), q, dk)
        if KQ_LAYOUT:
            pq = _e4m3(u, True) * factor
        else:
            history_valid = (m < qn) & (tile * LN < kn)
            if CAUSAL:
                history_valid &= tile * LN <= m + kn - qn
            maximum = tl.load(
                HIST + (tile * HQ + h) * TQ + qs + m,
                history_valid,
                -float("inf"),
            )
            # Keep -Inf for the factor: a fully masked row must reconstruct
            # zero even when a finite, strongly negative LSE makes exp2(-LSE) overflow.
            safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
            if PACKED_TAIL:
                if packed:
                    right_valid = (m < qn) & ((tile + 1) * LN < kn)
                    if CAUSAL:
                        # Earlier rows can precede the right logical tile. Its
                        # forward history is unwritten, and its probabilities are 0.
                        right_valid &= (tile + 1) * LN <= m + kn - qn
                    right_max = tl.load(
                        HIST + ((tile + 1) * HQ + h) * TQ + qs + m,
                        right_valid,
                        -float("inf"),
                    )
                    right_safe = tl.where(right_max == -float("inf"), 0.0, right_max)
                else:
                    right_max = maximum
                    right_safe = safe_max
                per_column_max = tl.where(col[None, :] < 32, safe_max[:, None], right_safe[:, None])
                factor_max = tl.where(col[None, :] < 32, maximum[:, None], right_max[:, None])
                pq = _e4m3(tl.exp2(scores - per_column_max + 8.0), True)
                pq *= tl.exp2(factor_max - lse[:, None] - 8.0)
            else:
                pq = _e4m3(tl.exp2(scores - safe_max[:, None] + 8.0), True)
                pq *= tl.exp2(maximum - lse - 8.0)[:, None]
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        pq = tl.where(keep, pq / (1.0 - DROPOUT), 0.0)
        dv = tl.dot(tl.trans(pq.to(tl.bfloat16)), do, dv)

        if D != 128:
            dp = (
                tl.trans(tl.dot(v, tl.trans(do)))
                if KQ_LAYOUT else tl.dot(do, tl.trans(v))
            ) * vs
            dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
            ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
            dk = tl.dot(tl.trans(ds), q, dk)

    ptr = ((ks + n[:, None]) * HQ + h) * D + d[None, :]
    tl.store(DK + ptr, dk * (SCALE * tl.load(QS)), km)
    tl.store(DV + ptr, dv, km)


@triton.jit
def _bwd_dkv_narrow_tail(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    DO,
    L2,
    HIST,
    DELTA,
    DK,
    DV,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
    KQ_LAYOUT: tl.constexpr = False,
):
    # A uniform branch preserves the original CTA order and launch count.
    tl.static_assert(LN == 224 and BN == 64)
    idx = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
    if idx % 4 == 3:
        _bwd_dkv(
            Q, K, V, QS, KS, VS, CQ, CK, SLOPES,
            DO, L2, HIST, DELTA, DK, DV, SEED,
            TQ, HQ, HK, D, SQ, SK, MAXK, SCALE,
            CAUSAL, WL, WR, SOFTCAP, ALIBI, SLOPE_BATCH,
            DROPOUT, VARLEN, BM, 32, LN, BD, HEAD_FIRST,
            TAIL_TILE=True, KQ_LAYOUT=KQ_LAYOUT,
        )
    else:
        _bwd_dkv(
            Q, K, V, QS, KS, VS, CQ, CK, SLOPES,
            DO, L2, HIST, DELTA, DK, DV, SEED,
            TQ, HQ, HK, D, SQ, SK, MAXK, SCALE,
            CAUSAL, WL, WR, SOFTCAP, ALIBI, SLOPE_BATCH,
            DROPOUT, VARLEN, BM, BN, LN, BD, HEAD_FIRST,
            TAIL_TILE=False, KQ_LAYOUT=KQ_LAYOUT,
        )


# The packed-metadata specialization intentionally has its own JIT body.
# Sharing this change with the ordinary dKV path regresses dense workloads.
# Keep score/probability/gradient math in sync with _bwd_dkv; only metadata
# placement differs. The host enables it on the existing long-varlen KQ path.
@triton.jit
def _packed_delta(OUT, DO, DELTA, L2, META, T: tl.constexpr, H: tl.constexpr,
                D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr):
    # Flatten in head-major order so the two metadata fields are contiguous.
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    m = (i % T) * H + i // T
    d = tl.arange(0, BD)
    ptr = m[:, None] * D + d[None, :]
    o = tl.load(OUT + ptr, (i[:, None] < T * H) & (d[None, :] < D), 0)
    do = tl.load(DO + ptr, (i[:, None] < T * H) & (d[None, :] < D), 0).to(tl.float32)
    value = tl.sum(o * do, 1)
    tl.store(DELTA + m, value, i < T * H)
    lse = tl.load(L2 + i, i < T * H, float("inf"))
    pair = tl.join(lse, value)
    tl.store(META + i[:, None] * 2 + tl.arange(0, 2)[None, :], pair, i[:, None] < T * H)


@triton.jit
def _bwd_dkv_packed_meta(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    DO,
    L2,
    HIST,
    DELTA,
    DK,
    DV,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
    TAIL_TILE: tl.constexpr = False,
    PACKED_TAIL: tl.constexpr = False,
    KQ_LAYOUT: tl.constexpr = False,
    META=None,
    PACKED_META: tl.constexpr = False,
):
    idx = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
    if PACKED_TAIL:
        tl.static_assert(BN == 64 and LN % BN == 32 and not TAIL_TILE)
        pair = idx // (2 * (LN // BN) + 1)
        block = idx % (2 * (LN // BN) + 1)
        packed = block == 2 * (LN // BN)
        tile = pair * 2 + tl.where(packed, 0, block // (LN // BN))
        offset = tl.where(packed, LN - 32, (block % (LN // BN)) * BN)
    elif TAIL_TILE:
        # The launch grid still has four physical CTAs per logical K=224 tile.
        # Only its last CTA uses BN=32; it starts at column 192.
        tl.static_assert(LN == 224 and BN == 32)
        tile, sub = idx // 4, 6
    else:
        tile = idx // tl.cdiv(LN, BN)
        sub = idx % tl.cdiv(LN, BN)
    h = tl.program_id(0) if HEAD_FIRST else tl.program_id(1)
    b = tl.program_id(2)
    qs, ks, qn, kn = _lengths(CQ, CK, b, SQ, SK, VARLEN)
    if PACKED_TAIL:
        col = tl.arange(0, BN)
        n0 = offset + tl.where(packed, col % 32, col)
        n = tile * LN + n0 + tl.where(packed & (col >= 32), LN, 0)
    else:
        n0 = sub * BN + tl.arange(0, BN)
        n = tile * LN + n0
        offset = sub * BN
    d = tl.arange(0, BD)
    kh = h // (HQ // HK)
    kp = ((ks + n[:, None]) * HK + kh) * D + d[None, :]
    km = (n[:, None] < kn) & (n0[:, None] < LN) & (d[None, :] < D)
    k, v = tl.load(K + kp, km, 0), tl.load(V + kp, km, 0)
    alpha = tl.load(QS) * tl.load(KS) * SCALE
    vs = tl.load(VS)
    slope = tl.load(SLOPES + b * SLOPE_BATCH + h) if ALIBI else 0.0
    seed = tl.load(SEED) if DROPOUT > 0 else 0
    dk, dv = tl.full((BN, BD), 0.0, tl.float32), tl.full((BN, BD), 0.0, tl.float32)
    # Hoist the causal bound out of the loop so Triton can pipeline Q/dO loads.
    first_m = tl.maximum(0, tile * LN + offset + qn - kn) // BM * BM if CAUSAL else 0
    for start_m in range(first_m, qn, BM):
        m = start_m + tl.arange(0, BM)
        qp = ((qs + m[:, None]) * HQ + h) * D + d[None, :]
        qm = (m[:, None] < qn) & (d[None, :] < D)
        q, do = tl.load(Q + qp, qm, 0), tl.load(DO + qp, qm, 0)
        if PACKED_META:
            field = tl.arange(0, 2)
            pair = tl.load(META + (h * TQ + qs + m[:, None]) * 2 + field[None, :],
                           m[:, None] < qn, tl.where(field[None, :] == 0, float("inf"), 0.0))
            lse, delta = tl.split(pair)
        else:
            lse = tl.load(L2 + h * TQ + qs + m, m < qn, float("inf"))
            delta = tl.load(DELTA + (qs + m) * HQ + h, m < qn, 0)
        lse = tl.where(lse == -float("inf"), float("inf"), lse)
        scores, deriv = _scores(
            tl.trans(tl.dot(k, tl.trans(q))) if KQ_LAYOUT else tl.dot(q, tl.trans(k)),
            m,
            n,
            qn,
            kn,
            alpha,
            slope,
            CAUSAL,
            WL,
            WR,
            SOFTCAP,
            ALIBI,
        )
        scores = tl.where(n0[None, :] < LN, scores, -float("inf"))
        # Shorten score lifetimes on the qualified long-varlen path.
        # Keep the original exponentials and all rounding operations.
        if KQ_LAYOUT:
            history_valid = (m < qn) & (tile * LN < kn)
            if CAUSAL:
                history_valid &= tile * LN <= m + kn - qn
            maximum = tl.load(
                HIST + (tile * HQ + h) * TQ + qs + m,
                history_valid,
                -float("inf"),
            )
            # Keep -Inf for the factor: a fully masked row must reconstruct
            # zero even when a finite, strongly negative LSE makes exp2(-LSE) overflow.
            safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
            if PACKED_TAIL:
                if packed:
                    right_valid = (m < qn) & ((tile + 1) * LN < kn)
                    if CAUSAL:
                        # Earlier rows can precede the right logical tile. Its
                        # forward history is unwritten, and its probabilities are 0.
                        right_valid &= (tile + 1) * LN <= m + kn - qn
                    right_max = tl.load(
                        HIST + ((tile + 1) * HQ + h) * TQ + qs + m,
                        right_valid,
                        -float("inf"),
                    )
                    right_safe = tl.where(right_max == -float("inf"), 0.0, right_max)
                else:
                    right_max = maximum
                    right_safe = safe_max
                per_column_max = tl.where(col[None, :] < 32, safe_max[:, None], right_safe[:, None])
                factor_max = tl.where(col[None, :] < 32, maximum[:, None], right_max[:, None])
                u = tl.exp2(scores - per_column_max + 8.0)
                factor = tl.exp2(factor_max - lse[:, None] - 8.0)
            else:
                u = tl.exp2(scores - safe_max[:, None] + 8.0)
                factor = tl.exp2(maximum - lse - 8.0)[:, None]
        p = tl.exp2(scores - lse[:, None])
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        if D == 128:
            dp = (
                tl.trans(tl.dot(v, tl.trans(do)))
                if KQ_LAYOUT else tl.dot(do, tl.trans(v))
            ) * vs
            dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
            ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
            dk = tl.dot(tl.trans(ds), q, dk)
        if KQ_LAYOUT:
            pq = _e4m3_probability_exp2(u) * factor
        else:
            history_valid = (m < qn) & (tile * LN < kn)
            if CAUSAL:
                history_valid &= tile * LN <= m + kn - qn
            maximum = tl.load(
                HIST + (tile * HQ + h) * TQ + qs + m,
                history_valid,
                -float("inf"),
            )
            # Keep -Inf for the factor: a fully masked row must reconstruct
            # zero even when a finite, strongly negative LSE makes exp2(-LSE) overflow.
            safe_max = tl.where(maximum == -float("inf"), 0.0, maximum)
            if PACKED_TAIL:
                if packed:
                    right_valid = (m < qn) & ((tile + 1) * LN < kn)
                    if CAUSAL:
                        # Earlier rows can precede the right logical tile. Its
                        # forward history is unwritten, and its probabilities are 0.
                        right_valid &= (tile + 1) * LN <= m + kn - qn
                    right_max = tl.load(
                        HIST + ((tile + 1) * HQ + h) * TQ + qs + m,
                        right_valid,
                        -float("inf"),
                    )
                    right_safe = tl.where(right_max == -float("inf"), 0.0, right_max)
                else:
                    right_max = maximum
                    right_safe = safe_max
                per_column_max = tl.where(col[None, :] < 32, safe_max[:, None], right_safe[:, None])
                factor_max = tl.where(col[None, :] < 32, maximum[:, None], right_max[:, None])
                pq = _e4m3(tl.exp2(scores - per_column_max + 8.0), True)
                pq *= tl.exp2(factor_max - lse[:, None] - 8.0)
            else:
                pq = _e4m3(tl.exp2(scores - safe_max[:, None] + 8.0), True)
                pq *= tl.exp2(maximum - lse - 8.0)[:, None]
        keep = _keep(seed, qs + m, n, h, TQ, MAXK, DROPOUT)
        pq = tl.where(keep, pq / (1.0 - DROPOUT), 0.0)
        dv = tl.dot(tl.trans(pq.to(tl.bfloat16)), do, dv)

        if D != 128:
            dp = (
                tl.trans(tl.dot(v, tl.trans(do)))
                if KQ_LAYOUT else tl.dot(do, tl.trans(v))
            ) * vs
            dp = tl.where(keep, dp / (1.0 - DROPOUT), 0.0)
            ds = (p * (dp - delta[:, None]) * deriv).to(tl.bfloat16)
            dk = tl.dot(tl.trans(ds), q, dk)

    ptr = ((ks + n[:, None]) * HQ + h) * D + d[None, :]
    tl.store(DK + ptr, dk * (SCALE * tl.load(QS)), km)
    tl.store(DV + ptr, dv, km)


@triton.jit
def _packed_dkv_narrow_tail(
    Q,
    K,
    V,
    QS,
    KS,
    VS,
    CQ,
    CK,
    SLOPES,
    DO,
    L2,
    HIST,
    DELTA,
    DK,
    DV,
    SEED,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    MAXK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WL: tl.constexpr,
    WR: tl.constexpr,
    SOFTCAP: tl.constexpr,
    ALIBI: tl.constexpr,
    SLOPE_BATCH: tl.constexpr,
    DROPOUT: tl.constexpr,
    VARLEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LN: tl.constexpr,
    BD: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
    KQ_LAYOUT: tl.constexpr = False,
    META=None,
    PACKED_META: tl.constexpr = False,
):
    # A uniform branch preserves the original CTA order and launch count.
    tl.static_assert(LN == 224 and BN == 64)
    idx = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
    if idx % 4 == 3:
        _bwd_dkv_packed_meta(
            Q, K, V, QS, KS, VS, CQ, CK, SLOPES,
            DO, L2, HIST, DELTA, DK, DV, SEED,
            TQ, HQ, HK, D, SQ, SK, MAXK, SCALE,
            CAUSAL, WL, WR, SOFTCAP, ALIBI, SLOPE_BATCH,
            DROPOUT, VARLEN, BM, 32, LN, BD, HEAD_FIRST,
            TAIL_TILE=True, KQ_LAYOUT=KQ_LAYOUT,
            META=META, PACKED_META=PACKED_META,
        )
    else:
        _bwd_dkv_packed_meta(
            Q, K, V, QS, KS, VS, CQ, CK, SLOPES,
            DO, L2, HIST, DELTA, DK, DV, SEED,
            TQ, HQ, HK, D, SQ, SK, MAXK, SCALE,
            CAUSAL, WL, WR, SOFTCAP, ALIBI, SLOPE_BATCH,
            DROPOUT, VARLEN, BM, BN, LN, BD, HEAD_FIRST,
            TAIL_TILE=False, KQ_LAYOUT=KQ_LAYOUT,
            META=META, PACKED_META=PACKED_META,
        )


@triton.jit
def _reduce_kv(
    DKP,
    DVP,
    DK,
    DV,
    N: tl.constexpr,
    D: tl.constexpr,
    HK: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = i // (HK * D)
    head = (i // D) % HK
    dim = i % D
    dk, dv = tl.full((BLOCK,), 0.0, tl.float32), tl.full((BLOCK,), 0.0, tl.float32)
    for g in range(GROUP):
        ptr = ((token * HK + head) * GROUP + g) * D + dim
        dk += tl.load(DKP + ptr, i < N, 0)
        dv += tl.load(DVP + ptr, i < N, 0)
    tl.store(DK + i, dk, i < N)
    tl.store(DV + i, dv, i < N)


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
        (
            sq,
            sk,
            maxq,
            maxk,
            batch,
            dropout,
            scale,
            causal,
            wl,
            wr,
            cap,
            mode,
            train,
        ) = config
        varlen = cq is not None
        shape = q.shape
        q, k, v = (x.contiguous().view(-1, x.shape[-2], x.shape[-1]) for x in (q, k, v))
        tq, hq, d = q.shape
        tk, hk, _ = k.shape
        q8, k8, v8 = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        valid = torch.empty((), device=q.device, dtype=torch.bool)
        compact_quantize = mode == "fa3" and q.numel() != k.numel()
        quantize_grid = (
            (max(1, triton.cdiv(q.numel(), 1024) + 2 * triton.cdiv(k.numel(), 1024)),)
            if compact_quantize
            else (max(1, triton.cdiv(max(q.numel(), k.numel()), 1024)), 3)
        )
        _quantize[quantize_grid](
            q,
            k,
            v,
            q8,
            k8,
            v8,
            qs,
            ks,
            vs,
            q.numel(),
            k.numel(),
            1024,
            valid,
            cq,
            ck,
            batch if varlen else 0,
            tq,
            tk,
            maxq,
            maxk,
            True,
            COMPACT=compact_quantize,
        )
        torch._assert_async(valid, "Invalid FP8 scale, cu_seqlens or max_seqlen")
        out = torch.empty_like(q)
        o32 = (
            torch.empty(q.shape, device=q.device, dtype=torch.float32) if train else out
        )
        l2 = torch.empty((hq, tq), device=q.device, dtype=torch.float32)
        ln = _block_n(d, mode, wl >= 0 or (wr >= 0 and not causal), cap > 0)
        bm, bn, bd = (
            32 if d > 128 else 128,
            triton.next_power_of_2(ln),
            max(16, triton.next_power_of_2(d)),
        )
        if bd == 256 and bn == 256:
            bn = 64
        history = (
            torch.empty(
                (triton.cdiv(maxk, ln), hq, tq), device=q.device, dtype=torch.float32
            )
            if train
            else l2
        )
        seed = (
            torch.randint(0, 2**31, (), device=q.device, dtype=torch.int64)
            if dropout
            else l2
        )
        kw = dict(
            TQ=tq,
            HQ=hq,
            HK=hk,
            D=d,
            SQ=sq,
            SK=sk,
            MAXK=maxk,
            SCALE=scale,
            CAUSAL=causal,
            WL=wl,
            WR=wr,
            SOFTCAP=cap,
            ALIBI=slopes is not None,
            SLOPE_BATCH=hq if slopes is not None and slopes.ndim == 2 else 0,
            DROPOUT=dropout,
            VARLEN=varlen,
            BM=bm,
            BN=bn,
            LN=ln,
            BD=bd,
        )
        native = _use_native(q, d, mode, dropout, wl, wr, cap, slopes, causal, maxq)
        native_d256 = _use_native_d256(q, d, mode, dropout, wl, wr, cap, slopes, causal, maxq, maxk)
        if tq and native:
            _native.forward(
                q8,
                k8,
                v8,
                qs,
                ks,
                vs,
                cq,
                ck,
                out,
                o32,
                l2,
                history,
                batch,
                maxq,
                maxk,
                scale,
                causal,
                train,
                128,
            )
        elif tq and native_d256:
            _native_d256.forward(
                q8, k8, v8, qs, ks, vs, cq, ck, out, o32, l2, history,
                batch, maxq, maxk, scale, causal, train, 64,
            )
        elif tq:
            _fwd[(triton.cdiv(maxq, bm), hq, batch)](
                q8,
                k8,
                v8,
                qs,
                ks,
                vs,
                cq,
                ck,
                slopes,
                out,
                o32,
                l2,
                history,
                seed,
                TRAIN=train,
                **kw,
                num_warps=8 if d <= 128 or bd == 256 else 4,
                num_stages=2 if d <= 128 else 1,
            )
        if train:
            ctx.save_for_backward(
                q8, k8, v8, qs, ks, vs, cq, ck, slopes, o32, l2, history, seed
            )
            ctx.native_forward = native or native_d256
            ctx.native_forward_d256 = native_d256
            ctx.native_backward = False
            ctx.kw, ctx.batch, ctx.maxq = kw, batch, maxq
            # Only reorder independent CTAs; each tile keeps its original math.
            ctx.head_first = mode == "fa3"
            # Short workloads and noncausal attention lose more to this branch
            # than they save on the 32 masked columns. Keep their original path.
            ctx.narrow_bwd_tail = (
                mode == "fa3"
                and d == 128
                and causal
                and hq >= 8
                and maxq >= 4096
                and maxk >= 2048
                and dropout == 0
                and wl == -1
                and wr == 0
                and cap == 0
                and slopes is None
                and torch.cuda.get_device_capability(q.device) == (8, 0)
            )
            # Single-sequence dense lengths come from shapes. For varlen,
            # existing async prefix validation establishes [0,tq]/[0,tk].
            ctx.native_dkv = (
                ctx.narrow_bwd_tail and batch == 1
                and _native_dkv is not None and _BACKEND != "triton"
                and scale == 128**-0.5
                and 4096 <= tq < 2**30 - 256
                and 2048 <= tk < 2**30 - 256
                and hq <= 65535
            )
            ctx.native_dkv_batched = (
                ctx.narrow_bwd_tail and 1 <= batch <= 65535
                and _native_dkv_batch is not None and _BACKEND != "triton"
                and 0 < tq < 2**30 - 256 and 0 < tk < 2**30 - 256
                and maxq < 2**30 - 256 and maxk < 2**30 - 256
                and scale <= torch.finfo(torch.float32).max and hq <= 65535
            )
            ctx.packed_bwd_tail = (
                mode == "fa3"
                and d in (64, 192)
                and ln == 160
                and maxq >= 1024
                and maxk >= 1024
                # D192 needs enough work to amortize the paired history handling.
                and (d == 64 or (hq >= 4 and hq * maxq >= 16384))
                and dropout == 0
                and wl == -1
                and wr == (0 if causal else -1)
                and cap == 0
                and slopes is None
                and torch.cuda.get_device_capability(q.device) == (8, 0)
            )
            ctx.shapes = (shape, (tk, hk, d) if varlen else (batch, sk, hk, d))
        ctx.mark_non_differentiable(l2)
        return out.view(shape), l2

    @staticmethod
    def backward(ctx, dout, _dlse):
        q, k, v, qs, ks, vs, cq, ck, slopes, o32, l2, history, seed = ctx.saved_tensors
        kw = ctx.kw
        tq, hq, d = q.shape
        tk, hk, _ = k.shape
        do = dout.contiguous().view_as(q)
        dq = torch.empty_like(q)
        dk, dv = torch.empty_like(k), torch.empty_like(v)
        dkp = torch.empty((tk, hq, d), device=q.device, dtype=torch.float32)
        dvp = torch.empty_like(dkp)
        delta = torch.empty((tq, hq), device=q.device, dtype=torch.float32)
        packed_meta = ctx.narrow_bwd_tail and (kw["VARLEN"] or ctx.native_dkv or ctx.native_dkv_batched)
        metadata = torch.empty((hq, tq, 2), device=q.device, dtype=torch.float32) if packed_meta else None
        if tq:
            if packed_meta:
                _packed_delta[(triton.cdiv(tq * hq, 32),)](o32, do, delta, l2, metadata, tq, hq, d, kw["BD"], 32)
            else:
                _delta[(triton.cdiv(tq * hq, 32),)](o32, do, delta, tq, hq, d, kw["BD"], 32)
        if tq:
            dq_kw = dict(
                kw, BM=32 if d > 128 else 64, BN=64, LN=64,
                HEAD_FIRST=ctx.head_first,
            )
            q_tiles = triton.cdiv(ctx.maxq, dq_kw["BM"])
            dq_grid = (hq, q_tiles, ctx.batch) if ctx.head_first else (q_tiles, hq, ctx.batch)
            _bwd_dq[dq_grid](
                q,
                k,
                v,
                qs,
                ks,
                vs,
                cq,
                ck,
                slopes,
                do,
                l2,
                delta,
                dq,
                seed,
                **dq_kw,
                num_warps=4,
                num_stages=2,
            )
        if tk:
            kv_kw = dict(
                kw, BM=64 if d <= 96 or d == 128 else 32,
                BN=min(64, kw["BN"]), HEAD_FIRST=ctx.head_first,
            )
            kv_tiles = triton.cdiv(kw["MAXK"], kw["LN"]) * triton.cdiv(kw["LN"], kv_kw["BN"])
            if ctx.packed_bwd_tail:
                kv_kw["PACKED_TAIL"] = True
                kv_tiles = (
                    triton.cdiv(triton.cdiv(kw["MAXK"], kw["LN"]), 2)
                    * (2 * (kw["LN"] // 64) + 1)
                )
            kv_grid = (hq, kv_tiles, ctx.batch) if ctx.head_first else (kv_tiles, hq, ctx.batch)
            dkv_kernel = _bwd_dkv_narrow_tail if ctx.narrow_bwd_tail else _bwd_dkv
            # Use K-by-Q MMA layouts on the measured long-varlen path.
            # Dense and short workloads retain the qualified original layout.
            if ctx.narrow_bwd_tail and kw["VARLEN"]:
                kv_kw["KQ_LAYOUT"] = True
                # Group K tiles by query head only on measured long sequences.
                # Shorter varlen workloads benefit from the original CTA order.
                if ctx.maxq >= 32768 and kw["MAXK"] >= 32768:
                    kv_kw["HEAD_FIRST"] = False
                    kv_grid = (kv_tiles, hq, ctx.batch)
            if packed_meta:
                dkv_kernel = _packed_dkv_narrow_tail
                kv_kw.update(META=metadata, PACKED_META=True)
            if d == 256 and dkv_kernel is _bwd_dkv:
                dkv_kernel = _bwd_dkv_compiled
            if (ctx.native_dkv and do.data_ptr() % 16 == 0
                    and (not kv_kw["HEAD_FIRST"] or triton.cdiv(tk, 224) * 4 <= 65535)):
                _native_dkv.backward_dkv(
                    q, k, v, do, qs, ks, vs, metadata, history, dkp, dvp,
                    kv_kw["HEAD_FIRST"] and not (
                        not kw["VARLEN"] and ctx.maxq >= 32768 and kw["MAXK"] >= 32768
                    ),
                )
            elif (ctx.native_dkv_batched and do.data_ptr() % 16 == 0
                    and (not kv_kw["HEAD_FIRST"] or triton.cdiv(kw["MAXK"], 224) * 4 <= 65535)):
                _native_dkv_batch.backward_dkv(
                    q, k, v, do, qs, ks, vs, metadata, history, dkp, dvp,
                    cq, ck, ctx.batch, ctx.maxq, kw["MAXK"], kw["SCALE"],
                    kv_kw["HEAD_FIRST"] and not (
                        not kw["VARLEN"] and ctx.maxq >= 32768 and kw["MAXK"] >= 32768
                    ),
                )
            else:
                dkv_kernel[kv_grid](
                    q,
                    k,
                    v,
                    qs,
                    ks,
                    vs,
                    cq,
                    ck,
                    slopes,
                    do,
                    l2,
                    history,
                    delta,
                    dkp,
                    dvp,
                    seed,
                    **kv_kw,
                    num_warps=8 if d > 128 else 4,
                    num_stages=2 if 96 < d <= 128 else 1,
                )
            _reduce_kv[(triton.cdiv(k.numel(), 512),)](
                dkp, dvp, dk, dv, k.numel(), d, hk, hq // hk, 512
            )
        return (
            dq.view(ctx.shapes[0]),
            dk.view(ctx.shapes[1]),
            dv.view(ctx.shapes[1]),
            *([None] * 7),
        )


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
    Backward uses fixed-order reductions. Stabilizing running maxima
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


# Explicit opt-in; an unset configuration returns the original JIT unchanged.
from qdq.flash_attn._compiler import configure_dq_compiler as _configure_dq_compiler
_bwd_dq = _configure_dq_compiler(_bwd_dq, phased=_bwd_dq_phased)

from qdq.flash_attn._compiler import configure_dkv_compiler as _configure_dkv_compiler
_bwd_dkv_compiled = _configure_dkv_compiler(_bwd_dkv)

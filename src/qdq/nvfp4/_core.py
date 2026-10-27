"""A100-compatible NVFP4 fake quantization for weights and activations.

This module simulates the numerical QDQ behavior of 1x16 NVFP4 using regular
PyTorch operations. It runs on A100 and does not require native FP4 hardware.
It does not pack FP4 values or accelerate GEMM.

Public entry points are split by operand:

* :func:`nvfp4_weight_qdq`: W QDQ with a dynamic tensor-wide weight amax.
* :func:`nvfp4_activation_qdq`: A QDQ with either a fixed input global scale
  or a dynamically computed activation amax.
* ``fake_*_quantization_ste`` variants: the same forward QDQ with an identity
  straight-through estimator in backward.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Literal, overload

import torch

from .._result import QDQResult, attach_identity_ste


FP4_E2M1_MIN = -6.0
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORMAL = 2.0**-6
FP8_E4M3_MIN_SUBNORMAL = 2.0**-9
NVFP4_BLOCK_SIZE = 16

_FP4_MAX_RECIPROCAL = 1.0 / FP4_E2M1_MAX
_GLOBAL_SCALE_NUMERATOR = FP8_E4M3_MAX * FP4_E2M1_MAX
_TRITON_FIXED_MIN_NUMEL = 1 << 16
_TRITON_DYNAMIC_MIN_NUMEL = 1 << 23

try:
    from ._triton import (
        compiled_triton_dynamic_qdq,
        compiled_triton_dynamic_qdq_with_params,
        compiled_triton_fixed_scale_qdq,
        compiled_triton_per_expert_dynamic_qdq,
        compiled_triton_per_expert_dynamic_qdq_with_params,
        triton_fixed_scale_qdq_with_params,
    )
except (ImportError, AttributeError):
    compiled_triton_dynamic_qdq = None
    compiled_triton_dynamic_qdq_with_params = None
    compiled_triton_fixed_scale_qdq = None
    compiled_triton_per_expert_dynamic_qdq = None
    compiled_triton_per_expert_dynamic_qdq_with_params = None
    triton_fixed_scale_qdq_with_params = None


__all__ = [
    "FP4_E2M1_MIN",
    "FP4_E2M1_MAX",
    "FP8_E4M3_MAX",
    "FP8_E4M3_MIN_NORMAL",
    "FP8_E4M3_MIN_SUBNORMAL",
    "NVFP4_BLOCK_SIZE",
    "calculate_input_global_scale",
    "nvfp4_weight_qdq",
    "nvfp4_activation_qdq",
    "compiled_nvfp4_weight_qdq",
    "compiled_nvfp4_activation_qdq",
    "fake_nvfp4_quantization_ste",
    "fake_nvfp4_weight_quantization_ste",
    "fake_nvfp4_activation_quantization_ste",
]


# ---------------------------------------------------------------------------
# Shared NVFP4 rounding and QDQ core
# ---------------------------------------------------------------------------


def _round_to_even_nonnegative(x: torch.Tensor) -> torch.Tensor:
    """Round a nonnegative tensor to integers using ties-to-even."""
    lower = torch.floor(x)
    fraction = x - lower
    lower_is_odd = (lower.to(torch.int32) & 1) != 0
    round_up = (fraction > 0.5) | (
        (fraction == 0.5) & lower_is_odd
    )
    return torch.where(round_up, lower + 1.0, lower)


def _round_to_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Software E4M3FN cast with round-to-nearest-even.

    Arithmetic-only implementation keeps this path usable on A100, where
    native NVFP4 instructions are unavailable.
    """
    sign = torch.sign(x)
    x_abs = torch.clamp(x.abs(), max=FP8_E4M3_MAX)
    is_zero = x_abs == 0
    is_subnormal = (x_abs < FP8_E4M3_MIN_NORMAL) & ~is_zero

    subnormal = _round_to_even_nonnegative(
        x_abs / FP8_E4M3_MIN_SUBNORMAL
    )
    # Eight subnormal quanta equal the smallest normal value.
    subnormal = torch.clamp(subnormal, 0, 8)
    subnormal = subnormal * FP8_E4M3_MIN_SUBNORMAL

    normal_input = torch.where(
        is_subnormal | is_zero,
        torch.full_like(x_abs, FP8_E4M3_MIN_NORMAL),
        x_abs,
    )
    exponent = torch.floor(torch.log2(normal_input))
    base = torch.pow(2.0, exponent)
    mantissa = _round_to_even_nonnegative(
        (normal_input / base - 1.0) * 8.0
    )
    carry = mantissa == 8
    mantissa = torch.where(carry, torch.zeros_like(mantissa), mantissa)
    exponent = torch.where(carry, exponent + 1.0, exponent)
    exponent = torch.clamp(exponent, min=-6.0, max=8.0)
    normal = (1.0 + mantissa / 8.0) * torch.pow(2.0, exponent)
    normal = torch.clamp(normal, max=FP8_E4M3_MAX)

    rounded = torch.where(is_subnormal, subnormal, normal)
    rounded = torch.where(is_zero, torch.zeros_like(rounded), rounded)
    return rounded * sign


def _cast_to_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Clamp and round values to E2M1 using native RNE boundaries."""
    sign = torch.sign(x)
    x_abs = torch.clamp(x.abs(), max=FP4_E2M1_MAX)

    rounded = torch.where(x_abs <= 0.25, 0.0, 0.5)
    rounded = torch.where(x_abs >= 0.75, 1.0, rounded)
    rounded = torch.where(x_abs > 1.25, 1.5, rounded)
    rounded = torch.where(x_abs >= 1.75, 2.0, rounded)
    rounded = torch.where(x_abs > 2.5, 3.0, rounded)
    rounded = torch.where(x_abs >= 3.5, 4.0, rounded)
    rounded = torch.where(x_abs > 5.0, 6.0, rounded)
    return rounded * sign


def _nvfp4_qdq_core(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Shared 1x16 NVFP4 QDQ core for W and A.

    ``input_global_scale`` is the FP32 encode/inverse global scale:

        input_global_scale = 448 * 6 / global_amax
    """
    groups = x.unflatten(-1, (-1, group_size))

    # x is already BF16/FP16 in the intended path. Its maximum is exactly
    # representable in the input dtype, so only the small scale tensor needs
    # promotion to FP32.
    block_amax = torch.amax(torch.abs(groups), dim=-1).float()

    # E4M3 block scale stored by NVFP4:
    #   fp8(input_global_scale * block_amax / 6)
    block_scale = input_global_scale * (
        block_amax * _FP4_MAX_RECIPROCAL
    )
    block_scale = _round_to_fp8_e4m3(block_scale)

    # A genuinely underflowed block scale stays zero, matching the validated
    # vLLM reference. The safe value is used only to avoid division by zero.
    scale_is_zero = block_scale == 0
    safe_block_scale = torch.where(
        scale_is_zero,
        torch.ones_like(block_scale),
        block_scale,
    )
    quant_multiplier = input_global_scale / safe_block_scale
    quant_multiplier = torch.where(
        scale_is_zero,
        torch.zeros_like(quant_multiplier),
        quant_multiplier,
    )

    # Keep normalization in FP32: BF16/FP16 normalization can move values
    # across an E2M1 bucket boundary. GEMM itself remains in the caller's dtype.
    normalized = torch.clamp(
        groups.float() * quant_multiplier.unsqueeze(-1),
        min=FP4_E2M1_MIN,
        max=FP4_E2M1_MAX,
    )
    quantized = _cast_to_fp4_e2m1(normalized).to(x.dtype)

    dequant_scale = block_scale / input_global_scale
    dequantized = quantized.float() * dequant_scale.unsqueeze(-1)
    return dequantized.flatten(-2).to(x.dtype)


def _nvfp4_qdq_with_params_core(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply QDQ and retain numerical E2M1 Q plus E4M3 block scale."""
    groups = x.unflatten(-1, (-1, group_size))
    block_amax = torch.amax(torch.abs(groups), dim=-1).float()
    block_scale = input_global_scale * (
        block_amax * _FP4_MAX_RECIPROCAL
    )
    block_scale = _round_to_fp8_e4m3(block_scale)

    scale_is_zero = block_scale == 0
    safe_block_scale = torch.where(
        scale_is_zero,
        torch.ones_like(block_scale),
        block_scale,
    )
    quant_multiplier = input_global_scale / safe_block_scale
    quant_multiplier = torch.where(
        scale_is_zero,
        torch.zeros_like(quant_multiplier),
        quant_multiplier,
    )
    normalized = torch.clamp(
        groups.float() * quant_multiplier.unsqueeze(-1),
        min=FP4_E2M1_MIN,
        max=FP4_E2M1_MAX,
    )
    q_groups = _cast_to_fp4_e2m1(normalized).to(x.dtype)
    dequant_scale = block_scale / input_global_scale
    output = (
        q_groups.float() * dequant_scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    return output, q_groups.flatten(-2), block_scale


_compiled_nvfp4_qdq_with_params_core = torch.compile(
    _nvfp4_qdq_with_params_core
)


_compiled_nvfp4_qdq_core = torch.compile(_nvfp4_qdq_core)


def _nvfp4_dynamic_qdq_core(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Measure tensor-wide amax and run QDQ in one compilable graph."""
    amax = x.abs().amax().float()
    input_global_scale = _GLOBAL_SCALE_NUMERATOR / amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    input_global_scale = torch.where(
        amax > 0,
        input_global_scale,
        torch.ones_like(input_global_scale),
    )
    return _nvfp4_qdq_core(x, input_global_scale, group_size)


_compiled_nvfp4_dynamic_qdq_core = torch.compile(
    _nvfp4_dynamic_qdq_core
)


def _nvfp4_dynamic_qdq_with_params_core(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep amax, scale selection and QDQ in the same graph as the default.

    Computing global_scale eagerly and then invoking the fixed-scale kernel
    is not numerically interchangeable with the fused dynamic graph: FP32
    rounding at an E2M1 boundary can change Q, even for BF16 weights.
    """
    amax = x.abs().amax().float()
    input_global_scale = _GLOBAL_SCALE_NUMERATOR / amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    input_global_scale = torch.where(
        amax > 0,
        input_global_scale,
        torch.ones_like(input_global_scale),
    )
    output, q, block_scale = _nvfp4_qdq_with_params_core(
        x, input_global_scale, group_size
    )
    return output, q, block_scale, input_global_scale.reshape(1)


_compiled_nvfp4_dynamic_qdq_with_params_core = torch.compile(
    _nvfp4_dynamic_qdq_with_params_core
)


def _nvfp4_per_expert_dynamic_qdq_core(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Vectorized reference for independently scaled expert token segments."""
    expert_ends = torch.cumsum(tokens_per_expert, dim=0)
    token_ids = torch.arange(
        x.shape[0],
        device=x.device,
        dtype=expert_ends.dtype,
    )
    token_to_expert = torch.searchsorted(
        expert_ends,
        token_ids,
        right=True,
    )

    token_amax = x.abs().amax(dim=-1).float()
    expert_amax = torch.zeros(
        tokens_per_expert.numel(),
        dtype=torch.float32,
        device=x.device,
    )
    expert_amax.scatter_reduce_(
        0,
        token_to_expert,
        token_amax,
        reduce="amax",
        include_self=True,
    )
    expert_scale = _GLOBAL_SCALE_NUMERATOR / expert_amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    expert_scale = torch.where(
        expert_amax > 0,
        expert_scale,
        torch.ones_like(expert_scale),
    )
    row_scale = expert_scale[token_to_expert].unsqueeze(-1)
    return _nvfp4_qdq_core(x, row_scale, group_size)


_compiled_nvfp4_per_expert_dynamic_qdq_core = torch.compile(
    _nvfp4_per_expert_dynamic_qdq_core
)


def _nvfp4_per_expert_dynamic_qdq_with_params_core(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-expert QDQ intermediates and expert global scales."""
    expert_ends = torch.cumsum(tokens_per_expert, dim=0)
    token_ids = torch.arange(
        x.shape[0],
        device=x.device,
        dtype=expert_ends.dtype,
    )
    token_to_expert = torch.searchsorted(
        expert_ends,
        token_ids,
        right=True,
    )
    token_amax = x.abs().amax(dim=-1).float()
    expert_amax = torch.zeros(
        tokens_per_expert.numel(),
        dtype=torch.float32,
        device=x.device,
    )
    expert_amax.scatter_reduce_(
        0,
        token_to_expert,
        token_amax,
        reduce="amax",
        include_self=True,
    )
    expert_scale = _GLOBAL_SCALE_NUMERATOR / expert_amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    expert_scale = torch.where(
        expert_amax > 0,
        expert_scale,
        torch.ones_like(expert_scale),
    )
    row_scale = expert_scale[token_to_expert].unsqueeze(-1)
    output, q, block_scale = _nvfp4_qdq_with_params_core(
        x,
        row_scale,
        group_size,
    )
    return output, q, block_scale, expert_scale


_compiled_nvfp4_per_expert_dynamic_qdq_with_params_core = torch.compile(
    _nvfp4_per_expert_dynamic_qdq_with_params_core
)


def _run_nvfp4_qdq_core(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Use the optimized current QDQ path on CUDA and eager on CPU."""
    core = _compiled_nvfp4_qdq_core if x.is_cuda else _nvfp4_qdq_core
    return core(x, input_global_scale, group_size)


def _run_nvfp4_dynamic_qdq_core(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Run dynamic-amax QDQ as one fused CUDA graph."""
    core = (
        _compiled_nvfp4_dynamic_qdq_core
        if x.is_cuda
        else _nvfp4_dynamic_qdq_core
    )
    return core(x, group_size)


def _can_use_triton_qdq(
    x: torch.Tensor,
    group_size: int,
    *,
    minimum_numel: int,
) -> bool:
    return (
        compiled_triton_fixed_scale_qdq is not None
        and x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float16)
        and group_size == NVFP4_BLOCK_SIZE
        and x.numel() >= minimum_numel
    )


def _run_fast_fixed_nvfp4_qdq_core(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Use the one-kernel Triton path when its supported fast path applies."""
    if _can_use_triton_qdq(
        x,
        group_size,
        minimum_numel=_TRITON_FIXED_MIN_NUMEL,
    ):
        assert compiled_triton_fixed_scale_qdq is not None
        return compiled_triton_fixed_scale_qdq(x, input_global_scale)
    return _run_nvfp4_qdq_core(x, input_global_scale, group_size)


def _run_fast_dynamic_nvfp4_qdq_core(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Choose the measured fastest exact dynamic-amax implementation."""
    if (
        compiled_triton_dynamic_qdq is not None
        and _can_use_triton_qdq(
            x,
            group_size,
            minimum_numel=_TRITON_DYNAMIC_MIN_NUMEL,
        )
    ):
        return compiled_triton_dynamic_qdq(x)
    return _run_nvfp4_dynamic_qdq_core(x, group_size)


def _run_fast_per_expert_dynamic_nvfp4_qdq_core(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Apply per-expert dynamic scaling without split/loop/cat."""
    if (
        compiled_triton_per_expert_dynamic_qdq is not None
        and _can_use_triton_qdq(
            x,
            group_size,
            minimum_numel=_TRITON_FIXED_MIN_NUMEL,
        )
    ):
        return compiled_triton_per_expert_dynamic_qdq(
            x,
            tokens_per_expert,
        )
    core = (
        _compiled_nvfp4_per_expert_dynamic_qdq_core
        if x.is_cuda
        else _nvfp4_per_expert_dynamic_qdq_core
    )
    return core(x, tokens_per_expert, group_size)


def _run_nvfp4_qdq_with_params(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the multi-output Triton kernel when its fast path applies."""
    if _can_use_triton_qdq(
        x,
        group_size,
        minimum_numel=_TRITON_FIXED_MIN_NUMEL,
    ):
        assert triton_fixed_scale_qdq_with_params is not None
        return triton_fixed_scale_qdq_with_params(
            x,
            input_global_scale,
        )
    core = (
        _compiled_nvfp4_qdq_with_params_core
        if x.is_cuda
        else _nvfp4_qdq_with_params_core
    )
    return core(x, input_global_scale, group_size)


def _run_dynamic_nvfp4_qdq_with_params(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure tensor amax and return QDQ plus all scale metadata."""
    if (
        compiled_triton_dynamic_qdq_with_params is not None
        and _can_use_triton_qdq(
            x,
            group_size,
            minimum_numel=_TRITON_DYNAMIC_MIN_NUMEL,
        )
    ):
        return compiled_triton_dynamic_qdq_with_params(x)
    # Mirror _run_fast_dynamic_nvfp4_qdq_core: below its Triton threshold
    # (or for unsupported dtype/layout), use a fused dynamic graph as well.
    # return_qparams changes which tensors are retained, not the algorithm.
    core = (
        _compiled_nvfp4_dynamic_qdq_with_params_core
        if x.is_cuda
        else _nvfp4_dynamic_qdq_with_params_core
    )
    return core(x, group_size)


def _run_per_expert_dynamic_nvfp4_qdq_with_params(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return QDQ metadata with one global scale per expert."""
    if (
        compiled_triton_per_expert_dynamic_qdq_with_params is not None
        and _can_use_triton_qdq(
            x,
            group_size,
            minimum_numel=_TRITON_FIXED_MIN_NUMEL,
        )
    ):
        return compiled_triton_per_expert_dynamic_qdq_with_params(
            x,
            tokens_per_expert,
        )
    core = (
        _compiled_nvfp4_per_expert_dynamic_qdq_with_params_core
        if x.is_cuda
        else _nvfp4_per_expert_dynamic_qdq_with_params_core
    )
    return core(x, tokens_per_expert, group_size)


def _validate_operand(
    x: torch.Tensor,
    *,
    name: str,
    group_size: int,
    require_2d: bool,
) -> None:
    if not x.is_floating_point():
        raise TypeError(f"Expected floating-point {name}, got {x.dtype}")
    if x.ndim == 0 or x.numel() == 0:
        raise ValueError(f"Expected nonempty {name} with at least one dimension")
    if require_2d and x.ndim != 2:
        raise ValueError(
            f"Expected 2D {name} tensor, got shape={tuple(x.shape)}"
        )
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if x.shape[-1] % group_size != 0:
        raise ValueError(
            f"Last dimension {x.shape[-1]} must be divisible by "
            f"group_size={group_size}"
        )


@lru_cache(maxsize=256)
def _cached_cuda_scalar(
    value: float,
    device_index: int,
) -> torch.Tensor:
    """Keep frequently reused Python scales on-device without reallocating."""
    return torch.tensor(
        value,
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


def _python_scalar_on_device(
    value: float,
    device: torch.device,
) -> torch.Tensor:
    if device.type == "cuda":
        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        return _cached_cuda_scalar(value, device_index)
    return torch.tensor(value, dtype=torch.float32, device=device)


def _coerce_scalar(
    value: torch.Tensor | float,
    *,
    device: torch.device,
    name: str,
    allow_zero: bool,
) -> torch.Tensor:
    """Validate and convert one scalar without synchronizing CUDA."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must contain exactly one value")
        # Validate a host value before transferring it to CUDA. For an
        # already-CUDA scale, avoiding .item() is essential to the hot path.
        if not value.is_cuda:
            host_value = float(value.detach().float().item())
            valid = math.isfinite(host_value) and (
                host_value >= 0 if allow_zero else host_value > 0
            )
            if not valid:
                qualifier = "nonnegative" if allow_zero else "positive"
                raise ValueError(f"{name} must be finite and {qualifier}")
        if value.device == device and value.dtype == torch.float32:
            if not value.requires_grad and value.ndim == 0:
                return value
            return value.detach().reshape(())
        return value.detach().to(device=device, dtype=torch.float32).reshape(())

    scalar_value = float(value)
    valid = math.isfinite(scalar_value) and (
        scalar_value >= 0 if allow_zero else scalar_value > 0
    )
    if not valid:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return _python_scalar_on_device(scalar_value, device)


def _coerce_tokens_per_expert(
    tokens_per_expert: torch.Tensor | Sequence[int],
    *,
    x: torch.Tensor,
) -> torch.Tensor:
    """Normalize expert token counts while avoiding CUDA synchronization."""
    if isinstance(tokens_per_expert, torch.Tensor):
        if tokens_per_expert.ndim != 1 or tokens_per_expert.numel() == 0:
            raise ValueError("tokens_per_expert must be a nonempty 1D tensor")
        if tokens_per_expert.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError("tokens_per_expert must contain integers")
        if not tokens_per_expert.is_cuda:
            counts = [int(value) for value in tokens_per_expert.tolist()]
            if any(value < 0 for value in counts):
                raise ValueError("tokens_per_expert must be nonnegative")
            if sum(counts) != x.shape[0]:
                raise ValueError(
                    "sum(tokens_per_expert) must equal x.shape[0]"
                )
        return tokens_per_expert.to(device=x.device, dtype=torch.int64)

    counts = [int(value) for value in tokens_per_expert]
    if not counts:
        raise ValueError("tokens_per_expert must be nonempty")
    if any(value < 0 for value in counts):
        raise ValueError("tokens_per_expert must be nonnegative")
    if sum(counts) != x.shape[0]:
        raise ValueError("sum(tokens_per_expert) must equal x.shape[0]")
    return torch.tensor(counts, dtype=torch.int64, device=x.device)


def calculate_input_global_scale(
    x: torch.Tensor,
    global_amax: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Return FP32 ``2688 / global_amax`` as a one-element tensor.

    When ``global_amax`` is omitted it is measured dynamically over all of
    ``x``. An all-zero tensor uses 1.0 because any positive scale reconstructs
    zero exactly.
    """
    if global_amax is None:
        amax = x.abs().amax().float()
    else:
        amax = _coerce_scalar(
            global_amax,
            device=x.device,
            name="global_amax",
            allow_zero=True,
        )

    scale = _GLOBAL_SCALE_NUMERATOR / amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    scale = torch.where(amax > 0, scale, torch.ones_like(scale))
    return scale.reshape(1)


def _resolve_activation_input_global_scale(
    activation: torch.Tensor,
    *,
    input_global_scale: torch.Tensor | float | None,
    global_amax: torch.Tensor | float | None,
) -> torch.Tensor:
    if input_global_scale is not None and global_amax is not None:
        raise ValueError(
            "Specify only one of input_global_scale and global_amax"
        )
    if input_global_scale is not None:
        return _coerce_scalar(
            input_global_scale,
            device=activation.device,
            name="input_global_scale",
            allow_zero=False,
        )
    return calculate_input_global_scale(activation, global_amax).reshape(())


# ---------------------------------------------------------------------------
# W QDQ
# ---------------------------------------------------------------------------


def nvfp4_weight_qdq(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Simulate 1x16 NVFP4 weight QDQ.

    W must be ``[out_features, in_features]``. The global amax is measured once
    over the complete weight tensor; every 16 consecutive input features share
    one E4M3 block scale.
    """
    _validate_operand(
        weight,
        name="weight",
        group_size=group_size,
        require_2d=True,
    )
    return _run_nvfp4_dynamic_qdq_core(weight, group_size)


def compiled_nvfp4_weight_qdq(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Compiled W QDQ using the same numerics as :func:`nvfp4_weight_qdq`."""
    _validate_operand(
        weight,
        name="weight",
        group_size=group_size,
        require_2d=True,
    )
    return _compiled_nvfp4_dynamic_qdq_core(weight, group_size)


@overload
def fake_nvfp4_weight_quantization_ste(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    *,
    return_qparams: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def fake_nvfp4_weight_quantization_ste(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    *,
    return_qparams: Literal[True],
) -> QDQResult: ...


@overload
def fake_nvfp4_weight_quantization_ste(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    *,
    return_qparams: bool,
) -> torch.Tensor | QDQResult: ...


def fake_nvfp4_weight_quantization_ste(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    *,
    return_qparams: bool = False,
) -> torch.Tensor | QDQResult:
    """Apply W QDQ in forward and pass ``dW`` through unchanged."""
    _validate_operand(
        weight,
        name="weight",
        group_size=group_size,
        require_2d=True,
    )
    return fake_nvfp4_quantization_ste(
        weight,
        group_size,
        return_qparams=return_qparams,
    )


# ---------------------------------------------------------------------------
# A QDQ
# ---------------------------------------------------------------------------


def nvfp4_activation_qdq(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Simulate 1x16 NVFP4 activation QDQ.

    Blocks are consecutive along the last dimension. Scale selection:

    * ``input_global_scale=131``: fixed/calibrated encode scale.
    * ``global_amax=value``: fixed calibrated amax, converted to ``2688/amax``.
    * neither: dynamically measure amax from the current activation tensor.

    ``global_amax`` is retained for compatibility. New code should prefer the
    unambiguous ``input_global_scale`` argument used by vLLM checkpoints.
    """
    _validate_operand(
        activation,
        name="activation",
        group_size=group_size,
        require_2d=False,
    )
    if input_global_scale is None and global_amax is None:
        return _run_nvfp4_dynamic_qdq_core(activation, group_size)
    scale = _resolve_activation_input_global_scale(
        activation,
        input_global_scale=input_global_scale,
        global_amax=global_amax,
    )
    return _run_nvfp4_qdq_core(
        activation,
        scale,
        group_size,
    )


def compiled_nvfp4_activation_qdq(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Compiled A QDQ using the same numerics as activation QDQ."""
    _validate_operand(
        activation,
        name="activation",
        group_size=group_size,
        require_2d=False,
    )
    if input_global_scale is None and global_amax is None:
        return _compiled_nvfp4_dynamic_qdq_core(activation, group_size)
    scale = _resolve_activation_input_global_scale(
        activation,
        input_global_scale=input_global_scale,
        global_amax=global_amax,
    )
    return _compiled_nvfp4_qdq_core(
        activation,
        scale,
        group_size,
    )


class _FakeNVFP4QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        group_size: int,
        input_global_scale: torch.Tensor,
    ) -> torch.Tensor:
        del ctx
        return _run_fast_fixed_nvfp4_qdq_core(
            x,
            input_global_scale,
            group_size,
        )

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError(
                "NVFP4 QDQ STE expected exactly one output gradient"
            )
        grad_output = grad_outputs[0]
        return grad_output, None, None


class _FakeNVFP4DynamicQuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        del ctx
        return _run_fast_dynamic_nvfp4_qdq_core(x, group_size)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError(
                "NVFP4 QDQ STE expected exactly one output gradient"
            )
        grad_output = grad_outputs[0]
        return grad_output, None


class _FakeNVFP4PerExpertDynamicQuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        del ctx
        return _run_fast_per_expert_dynamic_nvfp4_qdq_core(
            x,
            tokens_per_expert,
            group_size,
        )

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError(
                "NVFP4 QDQ STE expected exactly one output gradient"
            )
        grad_output = grad_outputs[0]
        return grad_output, None, None


@overload
def fake_nvfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def fake_nvfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: Literal[True],
) -> QDQResult: ...


@overload
def fake_nvfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: bool,
) -> torch.Tensor | QDQResult: ...


def fake_nvfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: bool = False,
) -> torch.Tensor | QDQResult:
    """Generic NVFP4 QDQ + identity STE for either W or A.

    Scale selection is shared with activation QDQ:

    * neither scale argument: dynamically measure tensor-wide amax;
    * ``input_global_scale=...``: use a fixed encode/inverse scale;
    * ``global_amax=...``: convert the fixed amax to ``2688 / amax``.
    * ``tokens_per_expert=...``: independently measure amax for each contiguous
      expert segment along dimension 0, without split/loop/cat.

    This generic function accepts any nonempty floating tensor whose last
    dimension is divisible by ``group_size``. Use the W/A wrappers when their
    more explicit names or W's 2D shape validation are desirable.

    ``return_qparams=True`` additionally returns numerical E2M1 ``q`` in the
    input dtype/shape, numerical FP32 E4M3 block scale, and the FP32 global
    encode scale. In per-expert mode, ``global_scale`` has one value per
    expert; otherwise it contains one tensor-wide value.
    """
    _validate_operand(
        x,
        name="tensor",
        group_size=group_size,
        require_2d=False,
    )
    if return_qparams:
        with torch.no_grad():
            if tokens_per_expert is not None:
                if x.ndim != 2:
                    raise ValueError(
                        "tokens_per_expert mode requires a 2D "
                        "[tokens, hidden] tensor"
                    )
                if input_global_scale is not None or global_amax is not None:
                    raise ValueError(
                        "tokens_per_expert currently supports dynamic "
                        "per-expert amax only; do not also specify a scale"
                    )
                expert_counts = _coerce_tokens_per_expert(
                    tokens_per_expert,
                    x=x,
                )
                dequantized, quantized, scale, resolved_global_scale = (
                    _run_per_expert_dynamic_nvfp4_qdq_with_params(
                        x,
                        expert_counts,
                        group_size,
                    )
                )
            elif input_global_scale is None and global_amax is None:
                dequantized, quantized, scale, resolved_global_scale = (
                    _run_dynamic_nvfp4_qdq_with_params(x, group_size)
                )
            else:
                resolved_global_scale = _resolve_activation_input_global_scale(
                    x,
                    input_global_scale=input_global_scale,
                    global_amax=global_amax,
                ).reshape(1)
                dequantized, quantized, scale = _run_nvfp4_qdq_with_params(
                    x,
                    resolved_global_scale.reshape(()),
                    group_size,
                )
        output = attach_identity_ste(x, dequantized)
        if hasattr(x, "main_grad"):
            output.main_grad = x.main_grad
        return QDQResult(
            output=output,
            q=quantized.detach(),
            scale=scale.detach(),
            global_scale=resolved_global_scale.detach(),
        )

    if tokens_per_expert is not None:
        if x.ndim != 2:
            raise ValueError(
                "tokens_per_expert mode requires a 2D [tokens, hidden] tensor"
            )
        if input_global_scale is not None or global_amax is not None:
            raise ValueError(
                "tokens_per_expert currently supports dynamic per-expert "
                "amax only; do not also specify a scale"
            )
        expert_counts = _coerce_tokens_per_expert(tokens_per_expert, x=x)
        if torch.is_grad_enabled() and x.requires_grad:
            output = _FakeNVFP4PerExpertDynamicQuantizationSTE.apply(
                x,
                expert_counts,
                group_size,
            )
        else:
            output = _run_fast_per_expert_dynamic_nvfp4_qdq_core(
                x,
                expert_counts,
                group_size,
            )
    elif input_global_scale is None and global_amax is None:
        if torch.is_grad_enabled() and x.requires_grad:
            output = _FakeNVFP4DynamicQuantizationSTE.apply(x, group_size)
        else:
            output = _run_fast_dynamic_nvfp4_qdq_core(x, group_size)
    else:
        scale = _resolve_activation_input_global_scale(
            x,
            input_global_scale=input_global_scale,
            global_amax=global_amax,
        )
        if torch.is_grad_enabled() and x.requires_grad:
            output = _FakeNVFP4QuantizationSTE.apply(x, group_size, scale)
        else:
            output = _run_fast_fixed_nvfp4_qdq_core(x, scale, group_size)
    if hasattr(x, "main_grad"):
        output.main_grad = x.main_grad
    return output


@overload
def fake_nvfp4_activation_quantization_ste(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    return_qparams: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def fake_nvfp4_activation_quantization_ste(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    return_qparams: Literal[True],
) -> QDQResult: ...


@overload
def fake_nvfp4_activation_quantization_ste(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    return_qparams: bool,
) -> torch.Tensor | QDQResult: ...


def fake_nvfp4_activation_quantization_ste(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    return_qparams: bool = False,
) -> torch.Tensor | QDQResult:
    """Apply A QDQ in forward and pass ``dA`` through unchanged."""
    _validate_operand(
        activation,
        name="activation",
        group_size=group_size,
        require_2d=False,
    )
    return fake_nvfp4_quantization_ste(
        activation,
        group_size,
        global_amax,
        input_global_scale=input_global_scale,
        return_qparams=return_qparams,
    )

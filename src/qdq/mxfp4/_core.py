"""vLLM-aligned OCP MXFP4 quantize-dequantize simulation."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F

from .._result import QDQResult, attach_identity_ste


MXFP4_BLOCK_SIZE = 32
_TRITON_MAX_GROUP_SIZE = 1024

_E2M1_CODEBOOK = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

try:
    from ._triton import (
        triton_dequant_mxfp4,
        triton_mxfp4_qdq,
        triton_mxfp4_qdq_with_params,
        triton_mxfp4_quantize,
    )
except (ImportError, AttributeError):
    triton_dequant_mxfp4 = None
    triton_mxfp4_qdq = None
    triton_mxfp4_qdq_with_params = None
    triton_mxfp4_quantize = None


def _validate_mxfp4_input(x: torch.Tensor, group_size: int) -> None:
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"Expected bfloat16 or float16 input, got {x.dtype}")
    if x.ndim == 0 or x.numel() == 0:
        raise ValueError("Expected a nonempty tensor with at least one dimension")
    if x.shape[-1] % 2 != 0:
        raise ValueError(
            "The last dimension must be divisible by 2 for packed E2M1; "
            f"got {x.shape[-1]}"
        )
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(
            f"group_size must be a positive even integer, got {group_size}"
        )


def _validate_compatibility_scale(
    value: torch.Tensor | float | None,
    *,
    name: str,
    allow_zero: bool,
) -> None:
    """Validate a no-op NVFP4-compatible scalar without CUDA synchronization."""
    if value is None:
        return
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must contain exactly one value")
        if value.is_cuda:
            return
        scalar = float(value.detach().float().item())
    else:
        scalar = float(value)
    valid = math.isfinite(scalar) and (
        scalar >= 0.0 if allow_zero else scalar > 0.0
    )
    if not valid:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")


def _validate_tokens_per_expert(
    tokens_per_expert: torch.Tensor | Sequence[int] | None,
    *,
    x: torch.Tensor,
) -> None:
    """Validate expert metadata without synchronizing CUDA hot paths."""
    if tokens_per_expert is None:
        return
    if x.ndim != 2:
        raise ValueError(
            "tokens_per_expert mode requires a 2D [tokens, hidden] tensor"
        )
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
        if tokens_per_expert.is_cuda:
            return
        counts = [int(value) for value in tokens_per_expert.tolist()]
    else:
        try:
            counts = [operator.index(value) for value in tokens_per_expert]
        except TypeError as error:
            raise TypeError(
                "tokens_per_expert must contain integers"
            ) from error
        if not counts:
            raise ValueError("tokens_per_expert must be nonempty")
    if any(value < 0 for value in counts):
        raise ValueError("tokens_per_expert must be nonnegative")
    if sum(counts) != x.shape[0]:
        raise ValueError("sum(tokens_per_expert) must equal x.shape[0]")


def _e8m0_scale_from_byte(scale: torch.Tensor) -> torch.Tensor:
    """Decode OCP E8M0 scale bytes to FP32, including exponent byte zero."""
    scale_i32 = scale.to(torch.int32)
    normal_bits = scale_i32 << 23
    bits = torch.where(
        scale_i32 == 0,
        torch.full_like(scale_i32, 0x00400000),
        normal_bits,
    )
    bits = torch.where(
        scale_i32 == 255,
        torch.full_like(scale_i32, 0x7FC00000),
        bits,
    )
    return bits.view(torch.float32)


def _mxfp4_quantize_reference(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch transcription of vLLM's portable MXFP4 quantizer."""
    _validate_mxfp4_input(x, group_size)
    quant_dim = x.shape[-1]
    outer_shape = x.shape[:-1]
    flat = x.reshape(-1, quant_dim)
    padded_dim = ((quant_dim + group_size - 1) // group_size) * group_size
    values = F.pad(flat, (0, padded_dim - quant_dim)).float()
    groups = values.reshape(-1, padded_dim // group_size, group_size)

    max_value = groups.abs().amax(dim=-1)
    max_bits = max_value.view(torch.int32)
    rounded_max_bits = (max_bits + 0x200000) & 0x7F800000
    rounded_exponent = rounded_max_bits >> 23
    scale_byte_i32 = torch.clamp(rounded_exponent - 2, min=0, max=254)
    scale_byte_i32 = torch.where(
        rounded_exponent == 255,
        torch.full_like(scale_byte_i32, 254),
        scale_byte_i32,
    )
    scale = scale_byte_i32.to(torch.uint8)
    dequant_scale = _e8m0_scale_from_byte(scale)
    quant_scale = torch.reciprocal(dequant_scale)
    scaled = groups * quant_scale.unsqueeze(-1)

    scaled_bits = scaled.contiguous().view(torch.int32).to(torch.int64)
    signs = scaled_bits & 0x80000000
    exponents = (scaled_bits >> 23) & 0xFF
    mantissas = scaled_bits & 0x7FFFFF

    adjusted_exponents = 126 - exponents
    safe_shifts = adjusted_exponents.clamp(min=0, max=31)
    folded_mantissas = 0x400000 | (mantissas >> 1)
    denormal_mantissas = folded_mantissas >> safe_shifts
    sticky = torch.where(
        adjusted_exponents >= 32,
        folded_mantissas != 0,
        (denormal_mantissas << safe_shifts) != folded_mantissas,
    )
    denormal_mantissas = denormal_mantissas | sticky.to(torch.int64)
    mantissas = torch.where(
        exponents < 127,
        denormal_mantissas,
        mantissas,
    )

    exponents = torch.maximum(exponents, torch.full_like(exponents, 126)) - 126
    rounding_bias = ((mantissas >> 22) & 1) + 0x1FFFFF
    rounded_mantissa = (mantissas + rounding_bias) >> 22
    e2m1_tmp = torch.minimum(
        (exponents << 1) + rounded_mantissa,
        torch.full_like(exponents, 0x7),
    )
    e2m1_value = ((signs >> 28) | e2m1_tmp).to(torch.uint8)

    logical_codes = e2m1_value.reshape(flat.shape[0], padded_dim)[..., :quant_dim]
    packed = logical_codes[..., 0::2] | (logical_codes[..., 1::2] << 4)
    packed = packed.reshape(*outer_shape, quant_dim // 2)
    scale = scale.reshape(*outer_shape, padded_dim // group_size)
    return packed, scale


def _dequant_mxfp4_reference(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
    group_size: int = MXFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Decode packed E2M1 values and E8M0 block scales."""
    if x.dtype != torch.uint8:
        raise TypeError(f"Expected packed uint8 MXFP4 values, got {x.dtype}")
    if scale.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 E8M0 scales, got {scale.dtype}")
    if float_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"Unsupported dequant dtype {float_dtype}")
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(
            f"group_size must be a positive even integer, got {group_size}"
        )
    if x.shape[:-1] != scale.shape[:-1]:
        raise ValueError("Packed values and scales must share outer dimensions")
    logical_dim = x.shape[-1] * 2
    expected_scale_dim = (logical_dim + group_size - 1) // group_size
    if scale.shape[-1] != expected_scale_dim:
        raise ValueError(
            f"Expected {expected_scale_dim} scale blocks, got {scale.shape[-1]}"
        )

    low = x & 0x0F
    high = x >> 4
    codes = torch.stack((low, high), dim=-1).reshape(*x.shape[:-1], logical_dim)
    magnitudes = codes & 0x07
    codebook = torch.tensor(
        _E2M1_CODEBOOK,
        dtype=torch.float32,
        device=x.device,
    )
    values = codebook[magnitudes.to(torch.int64)]
    values = torch.where((codes & 0x08) != 0, -values, values)

    decoded_scale = _e8m0_scale_from_byte(scale)
    expanded_scale = torch.repeat_interleave(
        decoded_scale,
        group_size,
        dim=-1,
    )[..., :logical_dim]
    return (values * expanded_scale).to(float_dtype)


def mxfp4_quantize(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize along the last dim; group 32 exactly matches vLLM MXFP4."""
    _validate_mxfp4_input(x, group_size)
    if (
        triton_mxfp4_quantize is not None
        and x.is_cuda
        and x.is_contiguous()
        and group_size <= _TRITON_MAX_GROUP_SIZE
    ):
        return triton_mxfp4_quantize(x, group_size)
    return _mxfp4_quantize_reference(x, group_size)


def _dequant_mxfp4(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
    group_size: int = MXFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize packed E2M1 values with configurable E8M0 groups."""
    if (
        triton_dequant_mxfp4 is not None
        and x.is_cuda
        and x.is_contiguous()
        and scale.is_contiguous()
        and float_dtype in (torch.bfloat16, torch.float16)
        and group_size <= _TRITON_MAX_GROUP_SIZE
    ):
        return triton_dequant_mxfp4(x, scale, float_dtype, group_size)
    return _dequant_mxfp4_reference(x, scale, float_dtype, group_size)


def _mxfp4_qdq(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Apply exact MXFP4 QDQ, using one fused kernel when possible."""
    _validate_mxfp4_input(x, group_size)
    if (
        triton_mxfp4_qdq is not None
        and x.is_cuda
        and x.is_contiguous()
        and group_size <= _TRITON_MAX_GROUP_SIZE
    ):
        return triton_mxfp4_qdq(x, group_size)
    quantized, scale = mxfp4_quantize(x, group_size)
    return _dequant_mxfp4(quantized, scale, x.dtype, group_size)


def _mxfp4_qdq_with_params_reference(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return QDQ output plus numerical Q and E8M0 scale."""
    packed, encoded_scale = _mxfp4_quantize_reference(x, group_size)
    logical_dim = x.shape[-1]
    low = packed & 0x0F
    high = packed >> 4
    codes = torch.stack((low, high), dim=-1).reshape(
        *x.shape[:-1],
        logical_dim,
    )
    codebook = torch.tensor(
        _E2M1_CODEBOOK,
        dtype=torch.float32,
        device=x.device,
    )
    q_float = codebook[(codes & 0x07).to(torch.int64)]
    q_float = torch.where((codes & 0x08) != 0, -q_float, q_float)
    q = q_float.to(x.dtype)
    scale = _e8m0_scale_from_byte(encoded_scale)
    expanded_scale = torch.repeat_interleave(
        scale,
        group_size,
        dim=-1,
    )[..., :logical_dim]
    output = (q_float * expanded_scale).to(x.dtype)
    return output, q, scale


def _mxfp4_qdq_with_params(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the single-kernel numerical-Q path when supported."""
    _validate_mxfp4_input(x, group_size)
    if (
        triton_mxfp4_qdq_with_params is not None
        and x.is_cuda
        and x.is_contiguous()
        and group_size <= _TRITON_MAX_GROUP_SIZE
    ):
        return triton_mxfp4_qdq_with_params(x, group_size)
    return _mxfp4_qdq_with_params_reference(x, group_size)


class _FakeMXFP4QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        del ctx
        return _mxfp4_qdq(x, group_size)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError("MXFP4 QDQ STE expected exactly one output gradient")
        return grad_outputs[0], None


@overload
def fake_mxfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def fake_mxfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: Literal[True],
) -> QDQResult: ...


@overload
def fake_mxfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: bool,
) -> torch.Tensor | QDQResult: ...


def fake_mxfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = MXFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    tokens_per_expert: torch.Tensor | Sequence[int] | None = None,
    return_qparams: bool = False,
) -> torch.Tensor | QDQResult:
    """Apply vLLM-aligned MXFP4 QDQ with an identity STE.

    vLLM/OCP MXFP4 uses 32-value blocks by default. This implementation also
    supports other positive even group sizes with the same E8M0/E2M1
    numerics. MXFP4 has no NVFP4-style tensor global scale; ``global_amax`` and
    ``input_global_scale`` are accepted for generic call-site compatibility,
    validated, and intentionally do not alter MXFP4 numerics. Likewise,
    ``tokens_per_expert`` needs no split: each row/block is already quantized
    independently, making split/quantize/cat bitwise equivalent to quantizing
    the complete 2D tensor. Python/CPU counts are validated fully. CUDA counts
    validate shape/dtype only so the hot path does not synchronize the host;
    their values remain a caller contract.

    ``return_qparams=True`` additionally returns the numerical E2M1 ``q`` in
    the input dtype/shape and decoded FP32 E8M0 block scale. No packed code is
    returned; the CUDA path writes all three outputs in one fused kernel.

    """
    _validate_mxfp4_input(x, group_size)
    if global_amax is not None and input_global_scale is not None:
        raise ValueError(
            "Specify only one of input_global_scale and global_amax"
        )
    _validate_compatibility_scale(
        global_amax,
        name="global_amax",
        allow_zero=True,
    )
    _validate_compatibility_scale(
        input_global_scale,
        name="input_global_scale",
        allow_zero=False,
    )
    _validate_tokens_per_expert(tokens_per_expert, x=x)
    if return_qparams:
        with torch.no_grad():
            dequantized, quantized, scale = _mxfp4_qdq_with_params(
                x,
                group_size,
            )
        x_out = attach_identity_ste(x, dequantized)
        if hasattr(x, "main_grad"):
            x_out.main_grad = x.main_grad
        return QDQResult(
            output=x_out,
            q=quantized.detach(),
            scale=scale.detach(),
        )

    x_out = _FakeMXFP4QuantizationSTE.apply(x, group_size)
    if hasattr(x, "main_grad"):
        x_out.main_grad = x.main_grad
    return x_out


__all__ = ["fake_mxfp4_quantization_ste"]

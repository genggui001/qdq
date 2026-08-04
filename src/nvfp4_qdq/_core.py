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

import torch


FP4_E2M1_MIN = -6.0
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORMAL = 2.0**-6
FP8_E4M3_MIN_SUBNORMAL = 2.0**-9
NVFP4_BLOCK_SIZE = 16

_FP4_MAX_RECIPROCAL = 1.0 / FP4_E2M1_MAX
_GLOBAL_SCALE_NUMERATOR = FP8_E4M3_MAX * FP4_E2M1_MAX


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


_compiled_nvfp4_qdq_core = torch.compile(_nvfp4_qdq_core)


def _run_nvfp4_qdq_core(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Use the optimized current QDQ path on CUDA and eager on CPU."""
    core = _compiled_nvfp4_qdq_core if x.is_cuda else _nvfp4_qdq_core
    return core(x, input_global_scale, group_size)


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


def _validate_input_global_scale(scale: torch.Tensor) -> torch.Tensor:
    scale = scale.to(dtype=torch.float32).reshape(-1)
    if scale.numel() != 1:
        raise ValueError("input_global_scale must contain exactly one value")
    if not bool(torch.isfinite(scale).all().item()) or not bool(
        (scale > 0).all().item()
    ):
        raise ValueError("input_global_scale must be finite and positive")
    return scale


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
        amax = torch.as_tensor(
            global_amax,
            dtype=torch.float32,
            device=x.device,
        ).reshape(-1)
        if amax.numel() != 1:
            raise ValueError("global_amax must contain exactly one value")
        if not bool(torch.isfinite(amax).all().item()) or not bool(
            (amax >= 0).all().item()
        ):
            raise ValueError("global_amax must be finite and nonnegative")
        amax = amax.reshape(())

    numerator = torch.tensor(
        _GLOBAL_SCALE_NUMERATOR,
        dtype=torch.float32,
        device=x.device,
    )
    scale = numerator / amax.clamp_min(torch.finfo(torch.float32).tiny)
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
        scale = torch.as_tensor(
            input_global_scale,
            dtype=torch.float32,
            device=activation.device,
        )
        return _validate_input_global_scale(scale)
    return calculate_input_global_scale(activation, global_amax)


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
    input_global_scale = calculate_input_global_scale(weight)
    return _run_nvfp4_qdq_core(
        weight,
        input_global_scale.reshape(()),
        group_size,
    )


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
    input_global_scale = calculate_input_global_scale(weight)
    return _compiled_nvfp4_qdq_core(
        weight,
        input_global_scale.reshape(()),
        group_size,
    )


def fake_nvfp4_weight_quantization_ste(
    weight: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
) -> torch.Tensor:
    """Apply W QDQ in forward and pass ``dW`` through unchanged."""
    _validate_operand(
        weight,
        name="weight",
        group_size=group_size,
        require_2d=True,
    )
    return fake_nvfp4_quantization_ste(weight, group_size)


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
    scale = _resolve_activation_input_global_scale(
        activation,
        input_global_scale=input_global_scale,
        global_amax=global_amax,
    )
    return _run_nvfp4_qdq_core(
        activation,
        scale.reshape(()),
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
    scale = _resolve_activation_input_global_scale(
        activation,
        input_global_scale=input_global_scale,
        global_amax=global_amax,
    )
    return _compiled_nvfp4_qdq_core(
        activation,
        scale.reshape(()),
        group_size,
    )


class _FakeNVFP4QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, group_size, input_global_scale):
        del ctx
        return _run_nvfp4_qdq_core(
            x,
            input_global_scale.reshape(()),
            group_size,
        )

    @staticmethod
    def backward(ctx, grad_output):
        del ctx
        return grad_output, None, None


def fake_nvfp4_quantization_ste(
    x: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Generic NVFP4 QDQ + identity STE for either W or A.

    Scale selection is shared with activation QDQ:

    * neither scale argument: dynamically measure tensor-wide amax;
    * ``input_global_scale=...``: use a fixed encode/inverse scale;
    * ``global_amax=...``: convert the fixed amax to ``2688 / amax``.

    This generic function accepts any nonempty floating tensor whose last
    dimension is divisible by ``group_size``. Use the W/A wrappers when their
    more explicit names or W's 2D shape validation are desirable.
    """
    _validate_operand(
        x,
        name="tensor",
        group_size=group_size,
        require_2d=False,
    )
    scale = _resolve_activation_input_global_scale(
        x,
        input_global_scale=input_global_scale,
        global_amax=global_amax,
    )
    output = _FakeNVFP4QuantizationSTE.apply(x, group_size, scale)
    if hasattr(x, "main_grad"):
        output.main_grad = x.main_grad
    return output


def fake_nvfp4_activation_quantization_ste(
    activation: torch.Tensor,
    group_size: int = NVFP4_BLOCK_SIZE,
    global_amax: torch.Tensor | float | None = None,
    *,
    input_global_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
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
    )

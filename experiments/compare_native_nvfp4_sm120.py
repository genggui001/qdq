#!/usr/bin/env python3
"""Compare BF16/QDQ with native NVFP4-A4 on RTX 5090-class SM120 GPUs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from rich import box
from rich.console import Console
from rich.table import Table


FP4_E2M1_MIN = -6.0
FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_NORMAL = 2.0**-6
FP8_E4M3_MIN_SUBNORMAL = 2.0**-9
NVFP4_BLOCK_SIZE = 16
FP4_E2M1_MAX_RECIPROCAL = 1.0 / FP4_E2M1_MAX
NVFP4_GLOBAL_SCALE_NUMERATOR = FP8_E4M3_MAX * FP4_E2M1_MAX
COMPARISON_COLUMNS = (
    "y_avg_abs",
    "y_max_abs",
    "loss_avg_abs",
    "loss_max_abs",
)
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = EXPERIMENT_DIR / "results"


def error_metrics(
    reference: torch.Tensor,
    actual: torch.Tensor,
) -> dict[str, float]:
    """Calculate quantization-error metrics in FP32."""
    reference_fp32 = reference.detach().float().reshape(-1)
    actual_fp32 = actual.detach().float().reshape(-1)
    error = actual_fp32 - reference_fp32

    error_l2 = torch.linalg.vector_norm(error)
    reference_l2 = torch.linalg.vector_norm(reference_fp32)
    error_rms = torch.sqrt(torch.mean(error.square()))
    reference_rms = torch.sqrt(torch.mean(reference_fp32.square()))
    tiny = torch.finfo(torch.float32).tiny

    relative_l2 = error_l2 / torch.clamp(reference_l2, min=tiny)
    normalized_rmse = error_rms / torch.clamp(reference_rms, min=tiny)
    cosine = F.cosine_similarity(
        reference_fp32.unsqueeze(0),
        actual_fp32.unsqueeze(0),
        dim=1,
        eps=tiny,
    )[0]
    sqnr_db = 20.0 * (
        torch.log10(torch.clamp(reference_l2, min=tiny))
        - torch.log10(torch.clamp(error_l2, min=tiny))
    )

    return {
        "mae": float(torch.mean(error.abs()).item()),
        "rmse": float(error_rms.item()),
        "normalized_rmse": float(normalized_rmse.item()),
        "relative_l2": float(relative_l2.item()),
        "max_abs_error": float(error.abs().max().item()),
        "cosine_similarity": float(cosine.item()),
        "sqnr_db": float(sqnr_db.item()),
        "reference_abs_max": float(reference_fp32.abs().max().item()),
        "actual_abs_max": float(actual_fp32.abs().max().item()),
    }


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
    """Software E4M3FN cast matching vLLM's float8e4nv scale rounding."""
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
    """Clamp and round to the E2M1 codebook with native tie thresholds."""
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


def _nvfp4_quantize_values(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E2M1 values and linear E4M3FN block scales.

    input_global_scale is the encode scale called input_global_scale_inv in
    loaded NVFP4 layers.
    """
    groups = x.unflatten(-1, (-1, block_size))

    # Since x is already BF16/FP16, abs/max in the input dtype returns exactly
    # the same representable maximum as promoting every element to FP32 first.
    # Only the much smaller block-scale tensor is promoted to FP32.
    block_amax = torch.amax(torch.abs(groups), dim=-1).float()

    # Match vLLM:
    #   sf = fp8(input_global_scale * block_amax / 6)
    # A block whose FP8 scale underflows to zero must stay zero. Do not force
    # it to the smallest subnormal scale.
    block_scale = input_global_scale * (
        block_amax * FP4_E2M1_MAX_RECIPROCAL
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

    # This full-size operation stays FP32. Lowering it to BF16/FP16 can move
    # values across E2M1 bucket boundaries and change the quantized code.
    scaled = torch.clamp(
        groups.float() * quant_multiplier.unsqueeze(-1),
        min=FP4_E2M1_MIN,
        max=FP4_E2M1_MAX,
    )
    quantized = _cast_to_fp4_e2m1(scaled).to(x.dtype)
    return quantized.flatten(-2), block_scale


def _nvfp4_qdq_core(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Quantize and dequantize using _nvfp4_quantize_values."""
    quantized, block_scale = _nvfp4_quantize_values(
        x,
        input_global_scale,
        block_size,
    )
    quantized = quantized.unflatten(-1, (-1, block_size))
    dequant_scale = block_scale / input_global_scale

    # E2M1 values are exactly representable in BF16 and FP16. Promote them
    # back to FP32 only inside the fused dequant multiply, then round once to
    # the original dtype.
    dequantized = quantized.float() * dequant_scale.unsqueeze(-1)
    return dequantized.flatten(-2).to(x.dtype)


def _pack_fp4_values(quantized: torch.Tensor) -> torch.Tensor:
    """Pack consecutive E2M1 values as low/high uint8 nibbles."""
    magnitude = quantized.abs()
    codes = torch.zeros_like(magnitude, dtype=torch.uint8)
    codes = torch.where(magnitude == 0.5, 1, codes)
    codes = torch.where(magnitude == 1.0, 2, codes)
    codes = torch.where(magnitude == 1.5, 3, codes)
    codes = torch.where(magnitude == 2.0, 4, codes)
    codes = torch.where(magnitude == 3.0, 5, codes)
    codes = torch.where(magnitude == 4.0, 6, codes)
    codes = torch.where(magnitude == 6.0, 7, codes)
    codes = codes | ((quantized < 0).to(torch.uint8) << 3)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()


def _unpack_fp4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack low/high FP4 nibbles without converting their values."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    return torch.stack((low, high), dim=-1).flatten(-2)


def _decode_fp4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Decode packed E2M1 codes to FP32, including the sign bit."""
    codebook = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=codes.device,
    )
    magnitude = codebook[(codes & 0x07).to(torch.long)]
    return magnitude * torch.where((codes & 0x08) != 0, -1.0, 1.0)


def _unswizzle_blockscale(
    scale: torch.Tensor,
    rows: int,
    scale_columns: int,
) -> torch.Tensor:
    """Recover valid row-major scales from the native 128x4 layout."""
    padded_rows, padded_columns = scale.shape
    recovered = scale.reshape(
        1,
        padded_rows // 128,
        padded_columns // 4,
        32,
        4,
        4,
    )
    recovered = recovered.permute(0, 1, 4, 3, 2, 5)
    recovered = recovered.reshape(padded_rows, padded_columns)
    return recovered[:rows, :scale_columns]


# The QDQ elementwise work is compiled/fused. The matrix multiplication below
# remains BF16 Tensor Core F.linear; it is intentionally not changed to FP32.
_compiled_nvfp4_qdq = torch.compile(_nvfp4_qdq_core)
_compiled_nvfp4_quantize_values = torch.compile(_nvfp4_quantize_values)
_compiled_pack_fp4_values = torch.compile(_pack_fp4_values)


def _compare_with_scaled_fp4_quant(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> dict[str, Any]:
    """Compare inline quantization with vLLM scaled_fp4_quant bit-by-bit."""
    from vllm._custom_ops import scaled_fp4_quant
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        swizzle_blockscale,
    )

    inline_values, inline_scale_linear = (
        _compiled_nvfp4_quantize_values(
            x,
            input_global_scale.reshape(()),
            NVFP4_BLOCK_SIZE,
        )
    )
    inline_packed = _compiled_pack_fp4_values(inline_values)
    inline_scale = swizzle_blockscale(
        inline_scale_linear.to(torch.float8_e4m3fn)
    )

    native_packed, native_scale = scaled_fp4_quant(
        x,
        input_global_scale.reshape(1),
        is_sf_swizzled_layout=True,
        backend="b12x",
    )
    if inline_packed.shape != native_packed.shape:
        raise RuntimeError(
            "FP4 shape mismatch: "
            f"inline={tuple(inline_packed.shape)}, "
            f"scaled_fp4_quant={tuple(native_packed.shape)}"
        )
    if inline_scale.shape != native_scale.shape:
        raise RuntimeError(
            "Scale shape mismatch: "
            f"inline={tuple(inline_scale.shape)}, "
            f"scaled_fp4_quant={tuple(native_scale.shape)}"
        )

    inline_codes = _unpack_fp4_codes(inline_packed)
    native_codes = _unpack_fp4_codes(native_packed)
    raw_code_mismatch = inline_codes != native_codes

    # Ignore the sign bit for zero when measuring numerical mismatch:
    # +0 and -0 use different nibbles but have identical E2M1 values.
    inline_decoded = _decode_fp4_codes(inline_codes)
    native_decoded = _decode_fp4_codes(native_codes)
    numeric_code_mismatch = inline_decoded != native_decoded

    rows, columns = x.shape
    scale_columns = columns // NVFP4_BLOCK_SIZE
    inline_scale_logical = _unswizzle_blockscale(
        inline_scale,
        rows,
        scale_columns,
    )
    native_scale_logical = _unswizzle_blockscale(
        native_scale,
        rows,
        scale_columns,
    )
    inline_scale_bytes = inline_scale_logical.view(torch.uint8)
    native_scale_bytes = native_scale_logical.view(torch.uint8)
    scale_bit_mismatch = inline_scale_bytes != native_scale_bytes
    scale_abs_error = (
        inline_scale_logical.float() - native_scale_logical.float()
    ).abs()

    inline_dequantized = inline_decoded.unflatten(
        -1, (-1, NVFP4_BLOCK_SIZE)
    ) * (
        inline_scale_linear / input_global_scale
    ).unsqueeze(-1)
    native_dequantized = native_decoded.unflatten(
        -1, (-1, NVFP4_BLOCK_SIZE)
    ) * (
        native_scale_logical.float() / input_global_scale
    ).unsqueeze(-1)
    qdq_abs_error = (
        inline_dequantized - native_dequantized
    ).abs()

    num_codes = inline_codes.numel()
    num_scales = inline_scale_logical.numel()
    raw_code_mismatch_count = int(raw_code_mismatch.sum().item())
    numeric_code_mismatch_count = int(
        numeric_code_mismatch.sum().item()
    )
    scale_mismatch_count = int(scale_bit_mismatch.sum().item())

    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "input_global_scale": float(input_global_scale.item()),
        "fp4_codes": num_codes,
        "fp4_raw_nibble_mismatch_count": raw_code_mismatch_count,
        "fp4_raw_nibble_mismatch_rate": (
            raw_code_mismatch_count / num_codes
        ),
        "fp4_numeric_mismatch_count": numeric_code_mismatch_count,
        "fp4_numeric_mismatch_rate": (
            numeric_code_mismatch_count / num_codes
        ),
        "fp8_scales": num_scales,
        "fp8_scale_bit_mismatch_count": scale_mismatch_count,
        "fp8_scale_bit_mismatch_rate": (
            scale_mismatch_count / num_scales
        ),
        "fp8_scale_max_abs_error": float(scale_abs_error.max().item()),
        "qdq_avg_abs_error": float(qdq_abs_error.mean().item()),
        "qdq_max_abs_error": float(qdq_abs_error.max().item()),
    }


def _format_count_rate(count: int, total: int, rate: float) -> str:
    return f"{count}/{total} ({rate:.3e})"


def _print_quantizer_comparison(
    comparisons: dict[str, dict[str, Any]],
) -> None:
    mismatch_table = Table(
        title="Inline quantizer vs scaled_fp4_quant: bit mismatch",
        box=box.SIMPLE_HEAVY,
        show_lines=True,
        header_style="bold",
    )
    mismatch_table.add_column("量化对象", no_wrap=True)
    mismatch_table.add_column("FP4 raw diff", justify="right")
    mismatch_table.add_column("FP4 value diff", justify="right")
    mismatch_table.add_column("FP8 scale diff", justify="right")

    for name, result in comparisons.items():
        mismatch_table.add_row(
            name,
            _format_count_rate(
                result["fp4_raw_nibble_mismatch_count"],
                result["fp4_codes"],
                result["fp4_raw_nibble_mismatch_rate"],
            ),
            _format_count_rate(
                result["fp4_numeric_mismatch_count"],
                result["fp4_codes"],
                result["fp4_numeric_mismatch_rate"],
            ),
            _format_count_rate(
                result["fp8_scale_bit_mismatch_count"],
                result["fp8_scales"],
                result["fp8_scale_bit_mismatch_rate"],
            ),
        )

    error_table = Table(
        title="Inline quantizer vs scaled_fp4_quant: numeric error",
        box=box.SIMPLE_HEAVY,
        show_lines=True,
        header_style="bold",
    )
    error_table.add_column("量化对象", no_wrap=True)
    error_table.add_column("FP8 scale max abs", justify="right")
    error_table.add_column("QDQ avg abs", justify="right")
    error_table.add_column("QDQ max abs", justify="right")
    for name, result in comparisons.items():
        error_table.add_row(
            name,
            f"{result['fp8_scale_max_abs_error']:.6e}",
            f"{result['qdq_avg_abs_error']:.6e}",
            f"{result['qdq_max_abs_error']:.6e}",
        )
    console = Console()
    console.print(mismatch_table)
    console.print(error_table)


def _quantizer_markdown_table(
    comparisons: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "## Inline quantizer vs scaled_fp4_quant",
        "",
        "| 量化对象 | FP4 raw nibble mismatch | "
        "FP4 numeric mismatch | FP8 scale bit mismatch | "
        "FP8 scale max abs | QDQ avg abs | QDQ max abs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in comparisons.items():
        lines.append(
            f"| {name} | "
            f"{_format_count_rate(result['fp4_raw_nibble_mismatch_count'], result['fp4_codes'], result['fp4_raw_nibble_mismatch_rate'])} | "
            f"{_format_count_rate(result['fp4_numeric_mismatch_count'], result['fp4_codes'], result['fp4_numeric_mismatch_rate'])} | "
            f"{_format_count_rate(result['fp8_scale_bit_mismatch_count'], result['fp8_scales'], result['fp8_scale_bit_mismatch_rate'])} | "
            f"{result['fp8_scale_max_abs_error']:.6e} | "
            f"{result['qdq_avg_abs_error']:.6e} | "
            f"{result['qdq_max_abs_error']:.6e} |"
        )
    return "\n".join(lines)


def _dynamic_input_global_scale(x: torch.Tensor) -> torch.Tensor:
    """Compute FP32 2688/amax, with a stable scale for an all-zero tensor."""
    # The maximum of BF16/FP16 inputs is itself exactly representable in the
    # input dtype, so promote only the final scalar.
    amax = x.abs().amax().float()
    numerator = torch.tensor(
        NVFP4_GLOBAL_SCALE_NUMERATOR,
        dtype=torch.float32,
        device=x.device,
    )
    scale = numerator / amax.clamp_min(torch.finfo(torch.float32).tiny)
    return torch.where(amax > 0, scale, torch.ones_like(scale)).reshape(1)


def nvfp4_qdq(
    x: torch.Tensor,
    *,
    input_global_scale: torch.Tensor | float | None = None,
    block_size: int = NVFP4_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """QDQ a 2D BF16/FP16 tensor and return (dequantized, encode scale)."""
    if not x.is_floating_point() or x.ndim != 2 or x.numel() == 0:
        raise ValueError("NVFP4 QDQ expects a nonempty 2D floating tensor")
    if block_size <= 0 or x.shape[-1] % block_size != 0:
        raise ValueError(
            f"K={x.shape[-1]} must be divisible by block_size={block_size}"
        )

    if input_global_scale is None:
        scale = _dynamic_input_global_scale(x)
    else:
        scale = torch.as_tensor(
            input_global_scale,
            dtype=torch.float32,
            device=x.device,
        ).reshape(-1)
        if scale.numel() != 1:
            raise ValueError("input_global_scale must contain one value")
        if not bool(torch.isfinite(scale).all().item()) or not bool(
            (scale > 0).all().item()
        ):
            raise ValueError("input_global_scale must be finite and positive")

    return _compiled_nvfp4_qdq(x, scale.reshape(()), block_size), scale


def _require_sm120(device: torch.device) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    capability = torch.cuda.get_device_capability(device)
    if capability != (12, 0):
        raise RuntimeError(
            "Native RTX 5090 NVFP4 test requires SM120, but got "
            f"{torch.cuda.get_device_name(device)} with capability={capability}"
        )

    torch_cuda_version = torch.version.cuda
    if torch_cuda_version is None:
        raise RuntimeError(
            "The installed PyTorch build has no CUDA runtime. Install the "
            "CUDA 13 wheel described in "
            "experiments/README_RTX5090_NATIVE_NVFP4.md."
        )
    try:
        torch_cuda_major = int(torch_cuda_version.split(".", maxsplit=1)[0])
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"Cannot parse torch.version.cuda={torch_cuda_version!r}"
        ) from error
    if torch_cuda_major < 13:
        raise RuntimeError(
            "FlashInfer b12x FP4 GEMM requires a CUDA 13+ PyTorch/vLLM "
            f"wheel, but torch.version.cuda={torch_cuda_version}. Merely "
            "installing a CUDA toolkit or updating nvcc does not change this "
            "value. Create a clean environment and reinstall with "
            "`uv pip install -r experiments/requirements-rtx5090.txt "
            "--torch-backend=cu130`."
        )

    try:
        import vllm
        from vllm.utils.flashinfer import has_flashinfer_b12x_gemm
    except ImportError as error:
        raise RuntimeError(
            "vLLM with FlashInfer b12x support is required. "
            "Install the packages described in "
            "experiments/README_RTX5090_NATIVE_NVFP4.md"
        ) from error

    if not has_flashinfer_b12x_gemm():
        raise RuntimeError(
            "FlashInfer b12x FP4 GEMM is unavailable. Verify that vLLM >= "
            "0.22, its matching FlashInfer package, and a CUDA >= 13.0 "
            "wheel are installed."
        )

    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "compute_capability": list(capability),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch_cuda_version,
        "vllm_version": vllm.__version__,
        "flashinfer_version": _package_version_or_unknown("flashinfer-python"),
        "native_backend": "FlashInfer b12x NVFP4 GEMM",
    }


def _package_version_or_unknown(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _make_problem(
    *,
    tokens: int,
    in_features: int,
    out_features: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    weight_std = math.sqrt(2.0 / in_features)
    activation = torch.randn(
        tokens, in_features, device=device, dtype=torch.float32
    ).to(torch.bfloat16)
    weight = torch.randn(
        out_features, in_features, device=device, dtype=torch.float32
    ).mul_(weight_std).to(torch.bfloat16)
    target = torch.randint(
        0,
        out_features,
        (tokens,),
        device=device,
        dtype=torch.int64,
    )
    return activation, weight, target, weight_std


def _bf16_reference(
    activation: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    output = F.linear(activation, weight)
    per_sample_loss = F.cross_entropy(
        output.float(), target, reduction="none"
    )
    return {
        "output": output.detach(),
        "per_sample_loss": per_sample_loss.detach(),
    }


def _compare_qdq_forward(
    *,
    tokens: int,
    in_features: int,
    out_features: int,
    seed: int,
    device: torch.device,
    group_size: int,
    activation_input_global_scale: float | None = None,
    quantize_activation: bool = True,
    quantize_weight: bool = True,
) -> dict[str, Any]:
    """Compare BF16 and software-QDQ forward output/loss without backward."""
    activation, weight, target, weight_std = _make_problem(
        tokens=tokens,
        in_features=in_features,
        out_features=out_features,
        seed=seed,
        device=device,
    )
    reference = _bf16_reference(activation, weight, target)

    if quantize_activation:
        activation_operand, activation_encode_scale = nvfp4_qdq(
            activation,
            input_global_scale=activation_input_global_scale,
            block_size=group_size,
        )
    else:
        activation_operand = activation
        activation_encode_scale = None

    if quantize_weight:
        weight_operand, weight_encode_scale = nvfp4_qdq(
            weight,
            input_global_scale=None,
            block_size=group_size,
        )
    else:
        weight_operand = weight
        weight_encode_scale = None

    # Keep the main GEMM on the BF16 Tensor Core path.
    output = F.linear(activation_operand, weight_operand)
    per_sample_loss = F.cross_entropy(
        output.float(), target, reduction="none"
    )

    output_metrics = error_metrics(reference["output"], output)
    loss_metrics = error_metrics(
        reference["per_sample_loss"], per_sample_loss
    )
    measured_activation_amax = float(
        activation.float().abs().amax().item()
    )
    effective_activation_amax = (
        NVFP4_GLOBAL_SCALE_NUMERATOR
        / float(activation_encode_scale.item())
        if activation_encode_scale is not None
        else None
    )

    return {
        "configuration": {
            "method": "software_qdq_forward",
            "qdq_implementation": (
                "inline E2M1/E4M3FN; direct input_global_scale; "
                "zero-preserving block scales"
            ),
            "qdq_compute_precision": (
                "input-dtype amax and E2M1 storage; FP32 scale math, "
                "normalization, and fused dequant multiply"
            ),
            "gemm": "BF16 torch.nn.functional.linear",
            "activation_quantized": quantize_activation,
            "weight_quantized": quantize_weight,
            "activation_scale_mode": (
                "not_applicable"
                if not quantize_activation
                else (
                    "fixed"
                    if activation_input_global_scale is not None
                    else "dynamic"
                )
            ),
            "measured_activation_amax": measured_activation_amax,
            "activation_input_global_scale": (
                float(activation_encode_scale.item())
                if activation_encode_scale is not None
                else None
            ),
            "activation_global_amax": effective_activation_amax,
            "weight_input_global_scale": (
                float(weight_encode_scale.item())
                if weight_encode_scale is not None
                else None
            ),
            "weight_initialization": "he_normal_fan_in",
            "weight_initialization_std": weight_std,
            "loss": "cross_entropy",
            "gradients_compared": False,
        },
        "comparison": {
            "y_avg_abs": output_metrics["mae"],
            "y_max_abs": output_metrics["max_abs_error"],
            "loss_avg_abs": loss_metrics["mae"],
            "loss_max_abs": loss_metrics["max_abs_error"],
        },
        "metrics": {
            "activation_operand": error_metrics(
                activation, activation_operand
            ),
            "weight_operand": error_metrics(weight, weight_operand),
            "forward_output": output_metrics,
            "per_sample_loss": loss_metrics,
        },
    }


def _native_nvfp4_a4(
    *,
    tokens: int,
    in_features: int,
    out_features: int,
    seed: int,
    device: torch.device,
    input_encode_global_scale: float | None,
) -> dict[str, Any]:
    """Run native activation quantization + shared weight quantization + b12x.

    FlashInfer/vLLM native FP4 operators are inference-only. This comparison
    measures the native forward output and CrossEntropy loss.
    """
    from vllm._custom_ops import scaled_fp4_quant
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        pad_nvfp4_activation_for_cutlass,
        pad_nvfp4_weight_for_cutlass,
        slice_nvfp4_output,
        swizzle_blockscale,
    )
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    activation, weight, target, weight_std = _make_problem(
        tokens=tokens,
        in_features=in_features,
        out_features=out_features,
        seed=seed,
        device=device,
    )
    reference = _bf16_reference(activation, weight, target)

    weight_amax = weight.float().abs().amax()
    weight_encode_scale = _dynamic_input_global_scale(weight)

    if input_encode_global_scale is None:
        activation_encode_scale = _dynamic_input_global_scale(activation)
        scale_mode = "dynamic"
    else:
        if input_encode_global_scale <= 0:
            raise ValueError("input_encode_global_scale must be positive")
        activation_encode_scale = torch.tensor(
            input_encode_global_scale,
            device=device,
            dtype=torch.float32,
        )
        scale_mode = "fixed"

    # W uses exactly the same software quantizer as the QDQ path, modeling
    # offline weight quantization.
    weight_values, weight_block_scale_linear = (
        _compiled_nvfp4_quantize_values(
            weight,
            weight_encode_scale.reshape(()),
            NVFP4_BLOCK_SIZE,
        )
    )
    weight_fp4 = _compiled_pack_fp4_values(weight_values)

    # Weight scale swizzling is layout-only: its values were already calculated
    # and rounded by the shared software quantizer.
    weight_block_scale = swizzle_blockscale(
        weight_block_scale_linear.to(torch.float8_e4m3fn)
    )

    # A is quantized online by the actual b12x activation quantizer, matching
    # the vLLM runtime path.
    activation_fp4, activation_block_scale = scaled_fp4_quant(
        activation,
        activation_encode_scale.reshape(1),
        is_sf_swizzled_layout=True,
        backend="b12x",
    )
    weight_fp4, weights_padding_bytes = pad_nvfp4_weight_for_cutlass(
        weight_fp4,
    )
    activation_fp4 = pad_nvfp4_activation_for_cutlass(
        activation_fp4,
        weights_padding_bytes,
    )

    alpha = torch.reciprocal(
        weight_encode_scale * activation_encode_scale
    ).reshape(1)
    output_native_raw = flashinfer_scaled_fp4_mm(
        activation_fp4,
        weight_fp4,
        activation_block_scale,
        weight_block_scale,
        alpha,
        torch.bfloat16,
        backend="b12x",
    )
    output_native_raw = slice_nvfp4_output(
        output_native_raw,
        out_features,
    )
    torch.cuda.synchronize(device)

    # CrossEntropy is evaluated from the real native kernel output.
    output_native = output_native_raw.detach()
    per_sample_loss_native = F.cross_entropy(
        output_native.float(), target, reduction="none"
    )

    output_metrics = error_metrics(reference["output"], output_native)
    loss_metrics = error_metrics(
        reference["per_sample_loss"], per_sample_loss_native
    )

    return {
        "configuration": {
            "method": f"native_nvfp4_a4_{scale_mode}",
            "activation_quantizer": (
                "vLLM scaled_fp4_quant backend=b12x"
            ),
            "weight_quantizer": (
                "same inline _nvfp4_quantize_values as software QDQ"
            ),
            "native_gemm": "FlashInfer b12x flashinfer_scaled_fp4_mm",
            "activation_scale_mode": scale_mode,
            "activation_input_global_scale": float(
                activation_encode_scale.item()
            ),
            "activation_global_amax": float(
                NVFP4_GLOBAL_SCALE_NUMERATOR
                / activation_encode_scale.item()
            ),
            "weight_input_global_scale": float(weight_encode_scale.item()),
            "weight_amax": float(weight_amax.item()),
            "weight_initialization": "he_normal_fan_in",
            "weight_initialization_std": weight_std,
            "loss": "cross_entropy",
            "gradients_compared": False,
        },
        "comparison": {
            "y_avg_abs": output_metrics["mae"],
            "y_max_abs": output_metrics["max_abs_error"],
            "loss_avg_abs": loss_metrics["mae"],
            "loss_max_abs": loss_metrics["max_abs_error"],
        },
        "metrics": {
            "forward_output": output_metrics,
            "per_sample_loss": loss_metrics,
        },
    }


def _markdown_table(methods: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        "| 方法名称 | " + " | ".join(COMPARISON_COLUMNS) + " |",
        "|---|" + "|".join("---:" for _ in COMPARISON_COLUMNS) + "|",
    ]
    for method_name, result in methods:
        comparison = result["comparison"]
        values = " | ".join(
            f"{comparison[column]:.6e}" for column in COMPARISON_COLUMNS
        )
        lines.append(f"| {method_name} | {values} |")
    return "\n".join(lines)


def _print_rich_table(methods: list[tuple[str, dict[str, Any]]]) -> None:
    table = Table(
        box=box.SIMPLE_HEAVY,
        show_lines=True,
        header_style="bold",
    )
    table.add_column("方法名称", no_wrap=True)
    for column in COMPARISON_COLUMNS:
        table.add_column(column, justify="right")
    for method_name, result in methods:
        comparison = result["comparison"]
        table.add_row(
            method_name,
            *(f"{comparison[column]:.6e}" for column in COMPARISON_COLUMNS),
        )
    Console().print(table)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fixed-input-global-scale", type=float, default=131.0)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "rtx5090_native_nvfp4_accuracy.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "rtx5090_native_nvfp4_accuracy.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.in_features % 32 != 0 or args.out_features % 32 != 0:
        raise ValueError(
            "For this native b12x comparison, in_features and out_features "
            "must both be divisible by 32"
        )
    device = torch.device(args.device)
    system = _require_sm120(device)

    common = {
        "tokens": args.tokens,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "seed": args.seed,
        "device": device,
        "group_size": 16,
    }
    bf16_result = _compare_qdq_forward(
        **common,
        quantize_activation=False,
        quantize_weight=False,
    )
    qdq_fixed_result = _compare_qdq_forward(
        **common,
        activation_input_global_scale=args.fixed_input_global_scale,
    )
    qdq_dynamic_result = _compare_qdq_forward(
        **common,
        activation_input_global_scale=None,
    )
    native_fixed_result = _native_nvfp4_a4(
        **{
            key: common[key]
            for key in (
                "tokens",
                "in_features",
                "out_features",
                "seed",
            )
        },
        device=device,
        input_encode_global_scale=args.fixed_input_global_scale,
    )
    native_dynamic_result = _native_nvfp4_a4(
        **{
            key: common[key]
            for key in (
                "tokens",
                "in_features",
                "out_features",
                "seed",
            )
        },
        device=device,
        input_encode_global_scale=None,
    )

    # Compare the quantization output itself, independently of GEMM. The
    # native W path above intentionally keeps using the inline quantizer; this
    # diagnostic calls scaled_fp4_quant for W only to expose any difference.
    diagnostic_activation, diagnostic_weight, _, _ = _make_problem(
        tokens=args.tokens,
        in_features=args.in_features,
        out_features=args.out_features,
        seed=args.seed,
        device=device,
    )
    fixed_activation_scale = torch.tensor(
        args.fixed_input_global_scale,
        dtype=torch.float32,
        device=device,
    )
    dynamic_activation_scale = _dynamic_input_global_scale(
        diagnostic_activation
    )
    dynamic_weight_scale = _dynamic_input_global_scale(diagnostic_weight)
    quantizer_comparisons = {
        "A 固定 input global scale": _compare_with_scaled_fp4_quant(
            diagnostic_activation,
            fixed_activation_scale,
        ),
        "A 动态 activation amax": _compare_with_scaled_fp4_quant(
            diagnostic_activation,
            dynamic_activation_scale,
        ),
        "W 动态 weight amax": _compare_with_scaled_fp4_quant(
            diagnostic_weight,
            dynamic_weight_scale,
        ),
    }

    methods = [
        ("BF16（A/W 均不量化）", bf16_result),
        ("QDQ 固定 input global scale", qdq_fixed_result),
        ("QDQ 动态 activation amax", qdq_dynamic_result),
        (
            "原生 A 量化 + 统一 W 量化 + b12x GEMM 固定 scale",
            native_fixed_result,
        ),
        (
            "原生 A 量化 + 统一 W 量化 + b12x GEMM 动态 amax",
            native_dynamic_result,
        ),
    ]
    _print_rich_table(methods)
    _print_quantizer_comparison(quantizer_comparisons)

    report = {
        "system": system,
        "test_configuration": {
            "tokens": args.tokens,
            "in_features": args.in_features,
            "out_features": args.out_features,
            "seed": args.seed,
            "dtype": "torch.bfloat16",
            "loss": "cross_entropy",
            "weight_initialization": "he_normal_fan_in",
            "fixed_input_global_scale": args.fixed_input_global_scale,
        },
        "methods": {name: result for name, result in methods},
        "quantizer_comparison": quantizer_comparisons,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(
        _markdown_table(methods)
        + "\n\n"
        + _quantizer_markdown_table(quantizer_comparisons)
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved Markdown: {args.output_markdown}")


if __name__ == "__main__":
    main()

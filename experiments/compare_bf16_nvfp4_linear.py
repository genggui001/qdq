#!/usr/bin/env python3
"""Compare BF16 Linear loss/backward with simulated NVFP4 W4A4 QDQ."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from nvfp4_qdq._core import (
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    fake_nvfp4_activation_quantization_ste,
    fake_nvfp4_quantization_ste,
)


def error_metrics(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    """Calculate common quantization-error metrics in FP32."""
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
        reference_fp32.unsqueeze(0), actual_fp32.unsqueeze(0), dim=1, eps=tiny
    )[0]
    # Subtract logarithms instead of dividing first, avoiding FP32 overflow
    # for an exact-match baseline whose error norm is zero.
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


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return resolved


def compare_linear(
    *,
    tokens: int = 256,
    in_features: int = 2048,
    out_features: int = 512,
    seed: int = 1234,
    device: str = "auto",
    group_size: int = 16,
    activation_global_amax: float | None = None,
    require_a100: bool = False,
    loss_name: str = "cross_entropy",
    quantize_activation: bool = True,
    quantize_weight: bool = True,
    compare_gradients: bool = True,
) -> dict[str, Any]:
    """Run one reproducible BF16-vs-NVFP4 W4A4 Linear comparison.

    Both paths use the same input, weight, and target. When
    ``compare_gradients`` is true, they also independently call backward and
    report dA/dW errors.
    """
    for name, value in {
        "tokens": tokens,
        "in_features": in_features,
        "out_features": out_features,
        "group_size": group_size,
    }.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if in_features % group_size != 0:
        raise ValueError("in_features must be divisible by group_size")
    if activation_global_amax is not None and activation_global_amax <= 0:
        raise ValueError("activation_global_amax must be positive")
    if loss_name not in {"mse", "cross_entropy"}:
        raise ValueError(
            f"loss_name must be 'mse' or 'cross_entropy', got {loss_name!r}"
        )

    target_device = _resolve_device(device)
    device_name = "CPU"
    compute_capability = None
    if target_device.type == "cuda":
        device_name = torch.cuda.get_device_name(target_device)
        compute_capability = list(torch.cuda.get_device_capability(target_device))
        if require_a100 and tuple(compute_capability) != (8, 0):
            raise RuntimeError(
                f"Expected an A100/SM80 GPU, got {device_name} "
                f"with compute capability {tuple(compute_capability)}"
            )
    elif require_a100:
        raise RuntimeError("--require-a100 was set, but the selected device is CPU")

    torch.manual_seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Generate in FP32, then cast once. Both branches start from exactly the
    # same BF16 values. Use He/Kaiming normal initialization:
    # W ~ N(0, 2 / fan_in).
    weight_std = math.sqrt(2.0 / in_features)
    activation_source = torch.randn(
        tokens, in_features, device=target_device, dtype=torch.float32
    ).to(torch.bfloat16)
    weight_source = torch.randn(
        out_features, in_features, device=target_device, dtype=torch.float32
    ).mul_(weight_std).to(torch.bfloat16)

    if loss_name == "mse":
        target = torch.randn(
            tokens, out_features, device=target_device, dtype=torch.float32
        ).to(torch.bfloat16)

        def calculate_per_sample_loss(output: torch.Tensor) -> torch.Tensor:
            elementwise_loss = F.mse_loss(
                output.float(), target.float(), reduction="none"
            )
            return elementwise_loss.flatten(start_dim=1).mean(dim=1)

        target_description = "BF16 Gaussian regression target"
    else:
        target = torch.randint(
            0,
            out_features,
            (tokens,),
            device=target_device,
            dtype=torch.int64,
        )

        def calculate_per_sample_loss(output: torch.Tensor) -> torch.Tensor:
            # Cross entropy consumes FP32 logits and integer class labels.
            return F.cross_entropy(output.float(), target, reduction="none")

        target_description = "int64 class indices"

    # BF16 reference path.
    activation_ref = activation_source.detach().clone().requires_grad_(
        compare_gradients
    )
    weight_ref = weight_source.detach().clone().requires_grad_(
        compare_gradients
    )
    output_ref = F.linear(activation_ref, weight_ref)
    per_sample_loss_ref = calculate_per_sample_loss(output_ref)
    loss_ref = per_sample_loss_ref.mean()
    if compare_gradients:
        output_ref.retain_grad()
        loss_ref.backward()
        output_grad_ref = output_ref.grad.detach().clone()
        activation_grad_ref = activation_ref.grad.detach().clone()
        weight_grad_ref = weight_ref.grad.detach().clone()

    # Test path. Depending on the selected baseline, it can quantize A+W,
    # quantize only W, or leave both operands in BF16. Quantized boundaries
    # use identity STE.
    activation_test = activation_source.detach().clone().requires_grad_(
        compare_gradients
    )
    weight_test = weight_source.detach().clone().requires_grad_(
        compare_gradients
    )
    activation_operand = (
        fake_nvfp4_activation_quantization_ste(
            activation_test,
            group_size=group_size,
            global_amax=activation_global_amax,
        )
        if quantize_activation
        else activation_test
    )
    weight_operand = (
        fake_nvfp4_quantization_ste(weight_test, group_size=group_size)
        if quantize_weight
        else weight_test
    )
    output_test = F.linear(activation_operand, weight_operand)
    per_sample_loss_test = calculate_per_sample_loss(output_test)
    loss_test = per_sample_loss_test.mean()
    if compare_gradients:
        output_test.retain_grad()
        loss_test.backward()

    measured_activation_amax = float(activation_source.float().abs().max().item())
    effective_activation_amax = None
    if quantize_activation:
        effective_activation_amax = (
            activation_global_amax
            if activation_global_amax is not None
            else measured_activation_amax
        )
    loss_ref_value = float(loss_ref.detach().item())
    loss_test_value = float(loss_test.detach().item())
    loss_abs_error = abs(loss_test_value - loss_ref_value)
    loss_relative_error = loss_abs_error / max(
        abs(loss_ref_value), torch.finfo(torch.float32).tiny
    )
    per_sample_loss_metrics = error_metrics(
        per_sample_loss_ref, per_sample_loss_test
    )
    output_metrics = error_metrics(output_ref, output_test)
    comparison = {
        "y_avg_abs": output_metrics["mae"],
        "y_max_abs": output_metrics["max_abs_error"],
        "loss_avg_abs": per_sample_loss_metrics["mae"],
        "loss_max_abs": per_sample_loss_metrics["max_abs_error"],
    }
    metrics = {
        "activation_operand": error_metrics(
            activation_source, activation_operand
        ),
        "weight_operand": error_metrics(weight_source, weight_operand),
        "forward_output": output_metrics,
        "per_sample_loss": per_sample_loss_metrics,
    }
    if compare_gradients:
        activation_grad_metrics = error_metrics(
            activation_grad_ref, activation_test.grad
        )
        weight_grad_metrics = error_metrics(weight_grad_ref, weight_test.grad)
        comparison.update(
            {
                "dw_avg_abs": weight_grad_metrics["mae"],
                "dw_max_abs": weight_grad_metrics["max_abs_error"],
                "da_avg_abs": activation_grad_metrics["mae"],
                "da_max_abs": activation_grad_metrics["max_abs_error"],
            }
        )
        metrics.update(
            {
                "backward_output_grad": error_metrics(
                    output_grad_ref, output_test.grad
                ),
                "backward_activation_grad": activation_grad_metrics,
                "backward_weight_grad": weight_grad_metrics,
            }
        )

    return {
        "configuration": {
            "operation": "output = activation @ weight.T",
            "dtype": "torch.bfloat16",
            "tokens": tokens,
            "in_features": in_features,
            "out_features": out_features,
            "group_size": group_size,
            "seed": seed,
            "weight_initialization": "he_normal_fan_in",
            "weight_initialization_std": weight_std,
            "loss": loss_name,
            "target": target_description,
            "loss_accumulation_dtype": "torch.float32",
            "activation_quantized": quantize_activation,
            "weight_quantized": quantize_weight,
            "gradients_compared": compare_gradients,
            "device": str(target_device),
            "device_name": device_name,
            "compute_capability": compute_capability,
            "activation_global_amax_mode": (
                "not_applicable"
                if not quantize_activation
                else ("fixed" if activation_global_amax is not None else "dynamic")
            ),
            "measured_activation_amax": measured_activation_amax,
            "effective_activation_global_amax": effective_activation_amax,
            "effective_activation_input_global_scale": (
                FP8_E4M3_MAX * FP4_E2M1_MAX / effective_activation_amax
                if effective_activation_amax is not None
                else None
            ),
        },
        "loss": {
            "bf16": loss_ref_value,
            "test": loss_test_value,
            "absolute_error": loss_abs_error,
            "relative_error": loss_relative_error,
        },
        "comparison": comparison,
        "metrics": metrics,
    }


def compare_vllm_nvfp4_a16(
    *,
    tokens: int = 256,
    in_features: int = 2048,
    out_features: int = 512,
    seed: int = 1234,
    device: str = "cuda",
    group_size: int = 16,
    require_a100: bool = False,
) -> dict[str, Any]:
    """Compare BF16 with vLLM's weight-only NVFP4 Marlin linear.

    ``apply_fp4_marlin_linear`` is an inference operator and has no native
    weight autograd. The backward comparison therefore uses identity-STE
    semantics: dLoss/dY comes from the actual Marlin output, dA uses the
    dequantized vLLM FP4 weight, and dW uses the unquantized BF16 activation.
    """
    if group_size != 16:
        raise ValueError("vLLM NVFP4 Marlin requires group_size=16")

    try:
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            apply_fp4_marlin_linear,
            is_fp4_marlin_supported,
            prepare_fp4_layer_for_marlin,
        )
        from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
            ref_nvfp4_quant,
        )
    except ImportError as error:
        raise RuntimeError(
            "vLLM with FP4 Marlin support is required for "
            "--include-vllm-marlin"
        ) from error

    target_device = _resolve_device(device)
    if target_device.type != "cuda":
        raise RuntimeError("vLLM FP4 Marlin requires a CUDA device")
    device_name = torch.cuda.get_device_name(target_device)
    compute_capability = list(torch.cuda.get_device_capability(target_device))
    if require_a100 and tuple(compute_capability) != (8, 0):
        raise RuntimeError(
            f"Expected an A100/SM80 GPU, got {device_name} "
            f"with compute capability {tuple(compute_capability)}"
        )
    if not is_fp4_marlin_supported():
        raise RuntimeError("vLLM reports that FP4 Marlin is unsupported")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    weight_std = math.sqrt(2.0 / in_features)
    activation_source = torch.randn(
        tokens, in_features, device=target_device, dtype=torch.float32
    ).to(torch.bfloat16)
    weight_source = torch.randn(
        out_features, in_features, device=target_device, dtype=torch.float32
    ).mul_(weight_std).to(torch.bfloat16)
    target = torch.randint(
        0,
        out_features,
        (tokens,),
        device=target_device,
        dtype=torch.int64,
    )

    # BF16 reference with real CrossEntropy backward.
    activation_ref = activation_source.detach().clone().requires_grad_(True)
    weight_ref = weight_source.detach().clone().requires_grad_(True)
    output_ref = F.linear(activation_ref, weight_ref)
    per_sample_loss_ref = F.cross_entropy(
        output_ref.float(), target, reduction="none"
    )
    per_sample_loss_ref.mean().backward()
    activation_grad_ref = activation_ref.grad.detach().clone()
    weight_grad_ref = weight_ref.grad.detach().clone()

    # Quantize W using vLLM's official reference quantizer. vLLM's CUDA
    # scaled_fp4_quant is not built for SM80 because A100 normally loads an
    # already-quantized checkpoint; the reference path produces the same
    # E2M1 values and E4M3 block scales needed for Marlin preparation.
    weight_amax = torch.amax(weight_source.float().abs())
    weight_encode_scale = torch.tensor(
        FP8_E4M3_MAX * FP4_E2M1_MAX,
        device=target_device,
        dtype=torch.float32,
    ) / torch.clamp(weight_amax, min=torch.finfo(torch.float32).tiny)
    fp4_values, block_scale_float = ref_nvfp4_quant(
        weight_source,
        weight_encode_scale,
        group_size,
    )
    block_scale = block_scale_float.to(torch.float8_e4m3fn)

    # Pack the earlier K value into the low nibble and the later one into the
    # high nibble, matching vLLM's checkpoint/Marlin input representation.
    fp4_codebook = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=target_device,
        dtype=torch.float32,
    )
    magnitude_codes = torch.searchsorted(
        fp4_codebook, fp4_values.abs()
    ).to(torch.uint8)
    signed_codes = magnitude_codes | (
        (fp4_values < 0).to(torch.uint8) << 3
    )
    packed_weight = signed_codes[:, 0::2] | (signed_codes[:, 1::2] << 4)
    weight_decode_scale = torch.reciprocal(weight_encode_scale).reshape(1)

    # Decode before Marlin mutates/reorders the layer tensors. This exact
    # dequantized W is used only for the identity-STE dA calculation.
    dequantized_weight = (
        fp4_values.unflatten(-1, (-1, group_size))
        * block_scale_float.unsqueeze(-1)
        * weight_decode_scale
    ).flatten(start_dim=1).to(torch.bfloat16)

    layer = torch.nn.Module()
    layer.input_size_per_partition = in_features
    layer.output_size_per_partition = out_features
    layer.params_dtype = torch.bfloat16
    layer.weight = torch.nn.Parameter(packed_weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(block_scale, requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(
        weight_decode_scale, requires_grad=False
    )
    prepare_fp4_layer_for_marlin(layer)

    # A remains BF16: this is NVFP4-A16, not W4A4.
    output_marlin_raw = apply_fp4_marlin_linear(
        input=activation_source,
        weight=layer.weight,
        weight_scale=layer.weight_scale,
        weight_global_scale=layer.weight_global_scale,
        workspace=layer.workspace,
        size_n=layer.output_size_per_partition,
        size_k=layer.input_size_per_partition,
        bias=None,
    )

    # The inference kernel has no autograd registration. Start the CE graph at
    # its actual output, then apply the explicit identity-STE linear backward.
    output_marlin = output_marlin_raw.detach().requires_grad_(True)
    per_sample_loss_marlin = F.cross_entropy(
        output_marlin.float(), target, reduction="none"
    )
    output_grad_marlin = torch.autograd.grad(
        per_sample_loss_marlin.mean(), output_marlin
    )[0]
    activation_grad_marlin = torch.matmul(output_grad_marlin, dequantized_weight)
    weight_grad_marlin = torch.matmul(
        output_grad_marlin.transpose(0, 1), activation_source
    )

    output_metrics = error_metrics(output_ref, output_marlin)
    loss_metrics = error_metrics(per_sample_loss_ref, per_sample_loss_marlin)
    activation_grad_metrics = error_metrics(
        activation_grad_ref, activation_grad_marlin
    )
    weight_grad_metrics = error_metrics(weight_grad_ref, weight_grad_marlin)

    return {
        "configuration": {
            "method": "vLLM apply_fp4_marlin_linear (NVFP4-A16)",
            "operation": "output = activation_bf16 @ weight_nvfp4.T",
            "dtype": "torch.bfloat16",
            "tokens": tokens,
            "in_features": in_features,
            "out_features": out_features,
            "group_size": group_size,
            "seed": seed,
            "weight_initialization": "he_normal_fan_in",
            "weight_initialization_std": weight_std,
            "loss": "cross_entropy",
            "loss_accumulation_dtype": "torch.float32",
            "device": str(target_device),
            "device_name": device_name,
            "compute_capability": compute_capability,
            "weight_amax": float(weight_amax.item()),
            "weight_encode_global_scale": float(weight_encode_scale.item()),
            "weight_quantizer": "vLLM ref_nvfp4_quant",
            "forward_kernel": "vLLM apply_fp4_marlin_linear",
            "activation_quantized": False,
            "backward": "identity STE; vLLM Marlin itself is inference-only",
        },
        "comparison": {
            "y_avg_abs": output_metrics["mae"],
            "y_max_abs": output_metrics["max_abs_error"],
            "loss_avg_abs": loss_metrics["mae"],
            "loss_max_abs": loss_metrics["max_abs_error"],
            "dw_avg_abs": weight_grad_metrics["mae"],
            "dw_max_abs": weight_grad_metrics["max_abs_error"],
            "da_avg_abs": activation_grad_metrics["mae"],
            "da_max_abs": activation_grad_metrics["max_abs_error"],
        },
        "metrics": {
            "forward_output": output_metrics,
            "per_sample_loss": loss_metrics,
            "backward_activation_grad": activation_grad_metrics,
            "backward_weight_grad": weight_grad_metrics,
            "marlin_vs_dequantized_weight_bf16_gemm": error_metrics(
                F.linear(activation_source, dequantized_weight),
                output_marlin,
            ),
        },
    }


def format_comparison_markdown(
    fixed_result: dict[str, Any],
    dynamic_result: dict[str, Any],
    vllm_marlin_result: dict[str, Any] | None = None,
    weight_only_result: dict[str, Any] | None = None,
    bf16_result: dict[str, Any] | None = None,
) -> str:
    """Format the requested fixed-vs-dynamic absolute-error table."""
    columns = (
        "y_avg_abs",
        "y_max_abs",
        "loss_avg_abs",
        "loss_max_abs",
        "dw_avg_abs",
        "dw_max_abs",
        "da_avg_abs",
        "da_max_abs",
    )
    lines = [
        "| 方法名称 | " + " | ".join(columns) + " |",
        "|---|" + "|".join("---:" for _ in columns) + "|",
    ]
    methods = []
    if bf16_result is not None:
        methods.append(("BF16（A/W 均不量化）", bf16_result))
    if weight_only_result is not None:
        methods.append(("仅 W QDQ（A16）", weight_only_result))
    methods.extend(
        [
        ("固定 input global scale", fixed_result),
        ("动态 activation amax", dynamic_result),
        ]
    )
    if vllm_marlin_result is not None:
        methods.append(
            (
                "vLLM `apply_fp4_marlin_linear` (NVFP4-A16)",
                vllm_marlin_result,
            )
        )
    for method_name, result in methods:
        comparison = result["comparison"]
        values = " | ".join(f"{comparison[name]:.6e}" for name in columns)
        lines.append(f"| {method_name} | {values} |")
    if vllm_marlin_result is not None:
        lines.extend(
            [
                "",
                "> vLLM Marlin 是 inference-only kernel；其 `dw/da` 使用真实 "
                "Marlin 前向产生的 CrossEntropy `dLoss/dY`，再按 identity-STE "
                "线性反向定义计算。",
            ]
        )
    return "\n".join(lines)


def _format_metrics(name: str, metrics: dict[str, float]) -> str:
    return (
        f"{name:<28} "
        f"rel_l2={metrics['relative_l2']:.6e}  "
        f"nrmse={metrics['normalized_rmse']:.6e}  "
        f"cos={metrics['cosine_similarity']:.8f}  "
        f"sqnr={metrics['sqnr_db']:.3f} dB  "
        f"mae={metrics['mae']:.6e}  "
        f"max={metrics['max_abs_error']:.6e}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--in-features", type=int, default=2048)
    parser.add_argument("--out-features", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N")
    parser.add_argument("--require-a100", action="store_true")
    parser.add_argument(
        "--loss",
        choices=("mse", "cross_entropy"),
        default="cross_entropy",
        help="Scalar objective independently evaluated by both paths",
    )
    parser.add_argument(
        "--compare-scale-modes",
        action="store_true",
        help="Compare fixed input global scale and dynamic activation amax",
    )
    parser.add_argument(
        "--include-vllm-marlin",
        action="store_true",
        help="Add vLLM apply_fp4_marlin_linear NVFP4-A16 comparison",
    )
    scale_group = parser.add_mutually_exclusive_group()
    scale_group.add_argument("--activation-global-amax", type=float)
    scale_group.add_argument(
        "--activation-input-global-scale",
        type=float,
        help="Converted with global_amax = 2688 / input_global_scale",
    )
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-markdown", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    activation_global_amax = args.activation_global_amax
    if args.activation_input_global_scale is not None:
        if args.activation_input_global_scale <= 0:
            raise ValueError("activation_input_global_scale must be positive")
        activation_global_amax = (
            FP8_E4M3_MAX * FP4_E2M1_MAX / args.activation_input_global_scale
        )

    common_arguments = {
        "tokens": args.tokens,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "seed": args.seed,
        "device": args.device,
        "group_size": args.group_size,
        "require_a100": args.require_a100,
        "loss_name": args.loss,
    }

    if args.compare_scale_modes:
        if activation_global_amax is None:
            raise ValueError(
                "--compare-scale-modes requires --activation-input-global-scale "
                "or --activation-global-amax"
            )
        fixed_result = compare_linear(
            **common_arguments,
            activation_global_amax=activation_global_amax,
        )
        dynamic_result = compare_linear(
            **common_arguments,
            activation_global_amax=None,
        )
        weight_only_result = compare_linear(
            **common_arguments,
            activation_global_amax=None,
            quantize_activation=False,
            quantize_weight=True,
        )
        bf16_result = compare_linear(
            **common_arguments,
            activation_global_amax=None,
            quantize_activation=False,
            quantize_weight=False,
        )
        vllm_marlin_result = None
        if args.include_vllm_marlin:
            if args.loss != "cross_entropy":
                raise ValueError(
                    "--include-vllm-marlin currently requires "
                    "--loss cross_entropy"
                )
            vllm_marlin_result = compare_vllm_nvfp4_a16(
                tokens=args.tokens,
                in_features=args.in_features,
                out_features=args.out_features,
                seed=args.seed,
                device=args.device,
                group_size=args.group_size,
                require_a100=args.require_a100,
            )
        markdown = format_comparison_markdown(
            fixed_result,
            dynamic_result,
            vllm_marlin_result,
            weight_only_result=weight_only_result,
            bf16_result=bf16_result,
        )
        print(markdown)

        result = {
            "fixed_input_global_scale": fixed_result,
            "dynamic_activation_amax": dynamic_result,
            "weight_only_qdq_a16": weight_only_result,
            "bf16_no_quantization": bf16_result,
        }
        if vllm_marlin_result is not None:
            result["vllm_apply_fp4_marlin_linear_nvfp4_a16"] = (
                vllm_marlin_result
            )
        if args.output_markdown is not None:
            args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
            args.output_markdown.write_text(markdown + "\n", encoding="utf-8")
            print(f"\nSaved Markdown report to {args.output_markdown}")
    else:
        if args.include_vllm_marlin:
            raise ValueError(
                "--include-vllm-marlin requires --compare-scale-modes"
            )
        result = compare_linear(
            **common_arguments,
            activation_global_amax=activation_global_amax,
        )

        print(json.dumps(result["configuration"], indent=2))
        print()
        loss = result["loss"]
        print(
            "loss                         "
            f"bf16={loss['bf16']:.8e}  "
            f"test={loss['test']:.8e}  "
            f"rel_error={loss['relative_error']:.6e}"
        )
        for name, metrics in result["metrics"].items():
            print(_format_metrics(name, metrics))

        if args.output_markdown is not None:
            raise ValueError(
                "--output-markdown is only supported with --compare-scale-modes"
            )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
            file.write("\n")
        print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()

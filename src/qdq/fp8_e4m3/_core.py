"""CUDA BF16 to scaled FP8 E4M3 fake quantization."""

from __future__ import annotations

from typing import Any

import torch


FP8_E4M3_DTYPE = torch.float8_e4m3fn
FP8_E4M3_MAX = torch.finfo(FP8_E4M3_DTYPE).max


def _absmax_scale(x: torch.Tensor) -> torch.Tensor:
    """Return the vLLM per-tensor scale convention: amax / 448."""
    scale = x.abs().amax().float() / FP8_E4M3_MAX
    return scale.clamp_min(torch.finfo(torch.float32).tiny)


def _quantize_bfloat16_to_fp8_e4m3(
    x: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Match the scaled saturating FP8 conversion used by vLLM."""
    if x.dtype != torch.bfloat16:
        raise TypeError(f"Expected bfloat16 input, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError("FP8 E4M3 QDQ requires a CUDA input")
    if scale.dtype != torch.float32 or scale.numel() != 1:
        raise ValueError("scale must be a scalar float32 tensor")
    if scale.item() <= 0:
        raise ValueError("scale must be positive")

    # A length-one FP32 tensor participates in regular tensor promotion, so
    # the division directly produces FP32 without materializing x.float().
    compute_scale = scale.reshape(1)
    scaled = x / compute_scale
    scaled = scaled.clamp(min=-FP8_E4M3_MAX, max=FP8_E4M3_MAX)
    return scaled.to(FP8_E4M3_DTYPE)


def _fp8_e4m3_qdq(
    x: torch.Tensor,
    scale: torch.Tensor | None,
) -> torch.Tensor:
    resolved_scale = _absmax_scale(x) if scale is None else scale
    quantized = _quantize_bfloat16_to_fp8_e4m3(x, resolved_scale)
    return (quantized.float() * resolved_scale).to(x.dtype)


def _per_token_fp8_e4m3_quantize(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each row with an optional FP32 scale and return ``(Q, S)``."""
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"Expected bfloat16 or float16 input, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(
            f"Expected a 2D [tokens, hidden] tensor, got shape={tuple(x.shape)}"
        )
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("Expected nonempty token and hidden dimensions")
    if scale is not None:
        expected_shape = (x.shape[0], 1)
        if scale.shape != expected_shape:
            raise ValueError(
                f"Per-token scale must have shape {expected_shape}, "
                f"got {tuple(scale.shape)}"
            )
        if scale.dtype != torch.float32:
            raise ValueError("Per-token scale must have dtype float32")
    if not x.is_cuda:
        raise ValueError("Per-token FP8 E4M3 quantization requires CUDA")
    if scale is not None and scale.device != x.device:
        raise ValueError("Per-token scale must be on the same device as x")

    if scale is None:
        scales = x.abs().amax(dim=1, keepdim=True).float() / FP8_E4M3_MAX
        scales = scales.clamp_min(torch.finfo(torch.float32).tiny)
    else:
        scales = scale
    scaled = x / scales
    quantized = scaled.clamp(
        min=-FP8_E4M3_MAX,
        max=FP8_E4M3_MAX,
    ).to(FP8_E4M3_DTYPE)
    return quantized, scales


def _per_token_fp8_e4m3_qdq(
    x: torch.Tensor,
    scale: torch.Tensor | None,
) -> torch.Tensor:
    quantized, scales = _per_token_fp8_e4m3_quantize(x, scale)
    return (quantized.float() * scales).to(x.dtype)


class _FakeFP8E4M3QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        per_token: bool,
    ) -> torch.Tensor:
        del ctx
        if per_token:
            return _per_token_fp8_e4m3_qdq(x, scale)
        return _fp8_e4m3_qdq(x, scale)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError(
                "FP8 E4M3 QDQ STE expected exactly one output gradient"
            )
        grad_output = grad_outputs[0]
        return grad_output, None, None


def fake_fp8_e4m3_quantization_ste(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    per_token: bool = False,
) -> torch.Tensor:
    """Apply tensor- or token-scaled FP8 E4M3 QDQ with an identity STE."""
    x_out = _FakeFP8E4M3QuantizationSTE.apply(x, scale, per_token)

    if hasattr(x, "main_grad"):
        x_out.main_grad = x.main_grad

    return x_out


__all__ = ["fake_fp8_e4m3_quantization_ste"]

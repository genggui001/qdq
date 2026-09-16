"""CUDA BF16 to scaled FP8 E4M3 fake quantization."""

from __future__ import annotations

from typing import Any, Literal, overload

import torch

from .._result import QDQResult, attach_identity_ste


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


def _per_token_group_size(
    hidden: int,
    token_group: int | None,
) -> int:
    if token_group is None:
        return hidden
    if token_group <= 0:
        raise ValueError(f"token_group must be positive, got {token_group}")
    if hidden % token_group != 0:
        raise ValueError(
            f"Last dimension {hidden} must be divisible by token_group={token_group}"
        )
    return token_group


def _dequant_per_token_fp8_e4m3(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype,
    token_group: int | None,
) -> torch.Tensor:
    if token_group is None:
        return (quantized.float() * scales).to(dtype)
    num_groups = quantized.shape[-1] // token_group
    return (
        quantized.unflatten(-1, (num_groups, token_group)).float()
        * scales.unsqueeze(-1)
    ).flatten(-2).to(dtype)


def _per_token_fp8_e4m3_quantize(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    token_group: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize each token along the last dim and return ``(Q, S)``."""
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"Expected bfloat16 or float16 input, got {x.dtype}")
    if x.ndim < 2:
        raise ValueError(
            f"Expected a tensor with shape [..., hidden], got shape={tuple(x.shape)}"
        )
    if any(size == 0 for size in x.shape):
        raise ValueError("Expected nonempty token and hidden dimensions")
    group_size = _per_token_group_size(x.shape[-1], token_group)
    num_groups = x.shape[-1] // group_size
    if scale is not None:
        expected_shape = (*x.shape[:-1], num_groups)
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

    if token_group is None:
        if scale is None:
            scales = x.abs().amax(dim=-1, keepdim=True).float() / FP8_E4M3_MAX
            scales = scales.clamp_min(torch.finfo(torch.float32).tiny)
        else:
            scales = scale
        scaled = x / scales
        quantized = scaled.clamp(
            min=-FP8_E4M3_MAX,
            max=FP8_E4M3_MAX,
        ).to(FP8_E4M3_DTYPE)
        return quantized, scales

    groups = x.unflatten(-1, (num_groups, group_size))
    if scale is None:
        scales = groups.abs().amax(dim=-1).float() / FP8_E4M3_MAX
        scales = scales.clamp_min(torch.finfo(torch.float32).tiny)
    else:
        scales = scale
    scaled = groups / scales.unsqueeze(-1)
    quantized = scaled.clamp(
        min=-FP8_E4M3_MAX,
        max=FP8_E4M3_MAX,
    ).to(FP8_E4M3_DTYPE)
    return quantized.flatten(-2), scales


def _per_token_fp8_e4m3_qdq(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    token_group: int | None = None,
) -> torch.Tensor:
    quantized, scales = _per_token_fp8_e4m3_quantize(x, scale, token_group)
    return _dequant_per_token_fp8_e4m3(quantized, scales, x.dtype, token_group)


class _FakeFP8E4M3QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        per_token: bool,
        token_group: int | None,
    ) -> torch.Tensor:
        del ctx
        if per_token:
            return _per_token_fp8_e4m3_qdq(x, scale, token_group)
        return _fp8_e4m3_qdq(x, scale)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None, None, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError(
                "FP8 E4M3 QDQ STE expected exactly one output gradient"
            )
        grad_output = grad_outputs[0]
        return grad_output, None, None, None


@overload
def fake_fp8_e4m3_quantization_ste(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    per_token: bool = False,
    token_group: int | None = None,
    return_qparams: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def fake_fp8_e4m3_quantization_ste(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    per_token: bool = False,
    token_group: int | None = None,
    return_qparams: Literal[True],
) -> QDQResult: ...


@overload
def fake_fp8_e4m3_quantization_ste(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    per_token: bool = False,
    token_group: int | None = None,
    return_qparams: bool,
) -> torch.Tensor | QDQResult: ...


def fake_fp8_e4m3_quantization_ste(
    x: torch.Tensor,
    scale: torch.Tensor | None = None,
    *,
    per_token: bool = False,
    token_group: int | None = None,
    return_qparams: bool = False,
) -> torch.Tensor | QDQResult:
    """Apply tensor- or token-scaled FP8 E4M3 QDQ with an identity STE.

    ``per_token=True`` treats every prefix of ``[..., hidden]`` as a token,
    including ``[T, H]`` and ``[B, T, H]``. ``token_group`` only applies with
    ``per_token=True``. When set, each token is split along the last dimension
    into groups of that size and one scale is computed per group.

    ``return_qparams=True`` additionally returns the native E4M3FN ``q`` and
    effective FP32 scale without changing the numerical QDQ operation.
    """
    if token_group is not None and not per_token:
        raise ValueError("token_group requires per_token=True")
    if return_qparams:
        with torch.no_grad():
            if per_token:
                quantized, resolved_scale = _per_token_fp8_e4m3_quantize(
                    x,
                    scale,
                    token_group,
                )
                dequantized = _dequant_per_token_fp8_e4m3(
                    quantized,
                    resolved_scale,
                    x.dtype,
                    token_group,
                )
            else:
                resolved_scale = _absmax_scale(x) if scale is None else scale
                quantized = _quantize_bfloat16_to_fp8_e4m3(
                    x,
                    resolved_scale,
                )
                dequantized = (quantized.float() * resolved_scale).to(x.dtype)
        x_out = attach_identity_ste(x, dequantized)
        if hasattr(x, "main_grad"):
            x_out.main_grad = x.main_grad
        return QDQResult(
            output=x_out,
            q=quantized.detach(),
            scale=resolved_scale.detach(),
        )

    x_out = _FakeFP8E4M3QuantizationSTE.apply(
        x,
        scale,
        per_token,
        token_group,
    )

    if hasattr(x, "main_grad"):
        x_out.main_grad = x.main_grad

    return x_out


__all__ = ["fake_fp8_e4m3_quantization_ste"]

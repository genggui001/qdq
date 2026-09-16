"""INT4 group-wise fake quantization."""

from __future__ import annotations

from typing import Any, Literal, overload

import torch

from .._result import QDQResult, attach_identity_ste


_TRITON_MIN_NUMEL = 1 << 16
_TRITON_MAX_GROUP_SIZE = 1024

try:
    from ._triton import triton_int4_qdq, triton_int4_qdq_with_params
except (ImportError, AttributeError):
    triton_int4_qdq = None
    triton_int4_qdq_with_params = None


def _int4_qdq_eager(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Run the original PyTorch INT4 QDQ algorithm unchanged."""
    m, n = x.shape
    block_size_m, block_size_n = 1, group_size

    assert n % block_size_n == 0, (
        "Input dimensions must be divisible by block sizes."
    )

    x_view = x.view(
        m // block_size_m,
        block_size_m,
        n // block_size_n,
        block_size_n,
    )

    x_max = x_view.abs().amax(dim=(1, 3), keepdim=True)

    q_min = -8
    q_max = 7
    scale_denom = (q_max - q_min) / 2.0

    x_scale = x_max / scale_denom
    x_scale = torch.where(
        x_scale == 0,
        torch.full_like(x_scale, torch.finfo(x_scale.dtype).eps),
        x_scale,
    )

    x_q = torch.round(x_view / x_scale)
    x_q = x_q.clamp(q_min, q_max)

    x_dequant_view = x_q * x_scale
    x_out = x_dequant_view.view_as(x).to(x.dtype)

    return x_out


def _int4_qdq_with_params_eager(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the original math and retain its numerical Q and group scales."""
    m, n = x.shape
    assert n % group_size == 0, (
        "Input dimensions must be divisible by block sizes."
    )
    x_view = x.view(m, 1, n // group_size, group_size)
    x_max = x_view.abs().amax(dim=(1, 3), keepdim=True)
    x_scale = x_max / 7.5
    x_scale = torch.where(
        x_scale == 0,
        torch.full_like(x_scale, torch.finfo(x_scale.dtype).eps),
        x_scale,
    )
    x_q = torch.round(x_view / x_scale).clamp(-8, 7)
    x_out = (x_q * x_scale).view_as(x).to(x.dtype)
    return (
        x_out,
        x_q.view_as(x).to(x.dtype),
        x_scale.reshape(m, n // group_size),
    )


def _can_use_triton_int4_qdq(
    x: torch.Tensor,
    group_size: int,
) -> bool:
    return (
        triton_int4_qdq is not None
        and x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.numel() >= _TRITON_MIN_NUMEL
        and group_size > 0
        and group_size <= _TRITON_MAX_GROUP_SIZE
    )


def _run_int4_qdq(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    m, n = x.shape
    del m
    assert n % group_size == 0, (
        "Input dimensions must be divisible by block sizes."
    )
    if _can_use_triton_int4_qdq(x, group_size):
        assert triton_int4_qdq is not None
        return triton_int4_qdq(x, group_size)
    return _int4_qdq_eager(x, group_size)


def _run_int4_qdq_with_params(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return QDQ output, original numerical Q and the group scale."""
    if x.shape[1] % group_size != 0:
        raise AssertionError(
            "Input dimensions must be divisible by block sizes."
        )
    if _can_use_triton_int4_qdq(x, group_size):
        assert triton_int4_qdq_with_params is not None
        return triton_int4_qdq_with_params(x, group_size)
    return _int4_qdq_with_params_eager(x, group_size)


class _FakeInt4QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        del ctx
        return _run_int4_qdq(x, group_size)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError(
                "INT4 QDQ STE expected exactly one output gradient"
            )
        grad_output = grad_outputs[0]
        return grad_output, None


@overload
def fake_int4_quantization_ste(
    x: torch.Tensor,
    group_size: int,
    *,
    return_qparams: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def fake_int4_quantization_ste(
    x: torch.Tensor,
    group_size: int,
    *,
    return_qparams: Literal[True],
) -> QDQResult: ...


@overload
def fake_int4_quantization_ste(
    x: torch.Tensor,
    group_size: int,
    *,
    return_qparams: bool,
) -> torch.Tensor | QDQResult: ...


def fake_int4_quantization_ste(
    x: torch.Tensor,
    group_size: int,
    *,
    return_qparams: bool = False,
) -> torch.Tensor | QDQResult:
    """Apply group-wise INT4 QDQ and identity STE.

    ``return_qparams=True`` additionally returns the original numerical
    ``x_q`` in the input dtype/shape and numerical scale shaped
    ``[rows, columns // group_size]``.
    """
    if return_qparams:
        with torch.no_grad():
            dequantized, quantized, scale = _run_int4_qdq_with_params(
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

    x_out = _FakeInt4QuantizationSTE.apply(x, group_size)

    if hasattr(x, "main_grad"):
        x_out.main_grad = x.main_grad

    return x_out


__all__ = ["fake_int4_quantization_ste"]

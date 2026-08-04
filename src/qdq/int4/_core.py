"""INT4 group-wise fake quantization."""

from __future__ import annotations

from typing import Any

import torch


class _FakeInt4QuantizationSTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        del ctx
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


def fake_int4_quantization_ste(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Apply the provided INT4 group-wise QDQ and identity STE."""
    x_out = _FakeInt4QuantizationSTE.apply(x, group_size)

    if hasattr(x, "main_grad"):
        x_out.main_grad = x.main_grad

    return x_out


__all__ = ["fake_int4_quantization_ste"]

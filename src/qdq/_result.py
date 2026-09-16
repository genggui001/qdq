"""Shared result type for optionally materialized QDQ intermediates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class QDQResult:
    """QDQ output and detached numerical quantization intermediates.

    ``output`` retains the identity-STE connection to the original input.
    ``q``, ``scale`` and ``global_scale`` are detached metadata and never
    participate in backward.
    """

    output: torch.Tensor
    q: torch.Tensor
    scale: torch.Tensor
    global_scale: torch.Tensor | None = None

    @property
    def dequantized(self) -> torch.Tensor:
        """Alias for :attr:`output`."""
        return self.output


class _AttachIdentitySTE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        del ctx, x
        return output

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[torch.Tensor, None]:
        del ctx
        if len(grad_outputs) != 1:
            raise RuntimeError("QDQ STE expected exactly one output gradient")
        return grad_outputs[0], None


def attach_identity_ste(
    x: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Attach identity backward to an already-computed QDQ output."""
    return _AttachIdentitySTE.apply(x, output.detach())


__all__ = ["QDQResult"]

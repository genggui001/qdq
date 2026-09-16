"""Optional fused Triton kernel for group-wise INT4 QDQ."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra import libdevice


_KERNEL_ELEMENTS = 4096


@triton.jit
def _int4_qdq_kernel(
    x_ptr,
    output_ptr,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    EPS: tl.constexpr,
):
    group_ids = (
        tl.program_id(0) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    )
    columns = tl.arange(0, BLOCK_SIZE)
    mask = (group_ids[:, None] < num_groups) & (
        columns[None, :] < GROUP_SIZE
    )
    offsets = group_ids[:, None] * GROUP_SIZE + columns[None, :]
    values = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    absolute_values = tl.abs(values)
    group_amax = tl.max(absolute_values, axis=1)
    has_nan = tl.sum(values != values, axis=1) != 0
    has_infinity = group_amax == float("inf")
    group_scale = (group_amax / 7.5).to(values.dtype)
    group_scale = tl.where(
        group_amax == 0.0,
        EPS,
        group_scale,
    ).to(values.dtype)

    normalized = (values / group_scale[:, None]).to(values.dtype)
    quantized = libdevice.rint(normalized.to(tl.float32))
    quantized = tl.clamp(quantized, -8.0, 7.0)
    dequantized = quantized * group_scale[:, None]
    output_bits = dequantized.to(values.dtype).to(tl.uint16, bitcast=True)
    output_bits = tl.where(
        (has_nan | has_infinity)[:, None],
        0x7FFF,
        output_bits,
    )
    output_bits_ptr = output_ptr.to(tl.pointer_type(tl.uint16))
    tl.store(output_bits_ptr + offsets, output_bits, mask=mask)


@triton_op("qdq_int4::groupwise_qdq", mutates_args={})
def triton_int4_qdq(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Apply fused group-wise INT4 QDQ to a contiguous CUDA tensor."""
    output = torch.empty_like(x)
    block_size = triton.next_power_of_2(group_size)
    block_groups = max(1, _KERNEL_ELEMENTS // block_size)
    num_groups = x.numel() // group_size
    grid = (triton.cdiv(num_groups, block_groups),)
    wrap_triton(_int4_qdq_kernel)[grid](
        x,
        output,
        num_groups,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_GROUPS=block_groups,
        EPS=torch.finfo(x.dtype).eps,
        num_warps=8,
    )
    return output


@triton.jit
def _int4_qdq_with_params_kernel(
    x_ptr,
    output_ptr,
    q_ptr,
    scale_ptr,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    EPS: tl.constexpr,
):
    group_ids = (
        tl.program_id(0) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    )
    columns = tl.arange(0, BLOCK_SIZE)
    mask = (group_ids[:, None] < num_groups) & (
        columns[None, :] < GROUP_SIZE
    )
    offsets = group_ids[:, None] * GROUP_SIZE + columns[None, :]
    values = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    group_amax = tl.max(tl.abs(values), axis=1)
    has_nan = tl.sum(values != values, axis=1) != 0
    has_infinity = group_amax == float("inf")
    group_scale = (group_amax / 7.5).to(values.dtype)
    group_scale = tl.where(group_amax == 0.0, EPS, group_scale).to(
        values.dtype
    )
    normalized = (values / group_scale[:, None]).to(values.dtype)
    quantized = libdevice.rint(normalized.to(tl.float32))
    quantized = tl.clamp(quantized, -8.0, 7.0)
    dequantized = quantized * group_scale[:, None]
    output_bits = dequantized.to(values.dtype).to(tl.uint16, bitcast=True)
    output_bits = tl.where(
        (has_nan | has_infinity)[:, None],
        0x7FFF,
        output_bits,
    )
    output_bits_ptr = output_ptr.to(tl.pointer_type(tl.uint16))
    tl.store(output_bits_ptr + offsets, output_bits, mask=mask)

    tl.store(q_ptr + offsets, quantized, mask=mask)
    tl.store(
        scale_ptr + group_ids,
        group_scale,
        mask=group_ids < num_groups,
    )


@triton_op("qdq_int4::groupwise_qdq_with_params", mutates_args={})
def triton_int4_qdq_with_params(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply INT4 QDQ and return output, original numerical Q and scale."""
    rows, columns = x.shape
    output = torch.empty_like(x)
    q = torch.empty_like(x)
    scale = torch.empty(
        (rows, columns // group_size),
        dtype=x.dtype,
        device=x.device,
    )
    block_size = triton.next_power_of_2(group_size)
    block_groups = max(1, _KERNEL_ELEMENTS // block_size)
    num_groups = x.numel() // group_size
    grid = (triton.cdiv(num_groups, block_groups),)
    wrap_triton(_int4_qdq_with_params_kernel)[grid](
        x,
        output,
        q,
        scale,
        num_groups,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_GROUPS=block_groups,
        EPS=torch.finfo(x.dtype).eps,
        num_warps=8,
    )
    return output, q, scale


__all__ = ["triton_int4_qdq", "triton_int4_qdq_with_params"]

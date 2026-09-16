"""Optional Triton kernels for NVFP4 QDQ."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


_KERNEL_BLOCK_SIZE = 4096


@triton.jit
def _round_to_even_nonnegative(y):
    lower = tl.floor(y)
    fraction = y - lower
    lower_is_odd = (lower.to(tl.int32) & 1) != 0
    return tl.where(
        (fraction > 0.5) | ((fraction == 0.5) & lower_is_odd),
        lower + 1.0,
        lower,
    )


@triton.jit
def _round_positive_e4m3(x):
    """E4M3FN RNE using FP32 bit operations for normal values."""
    x = tl.clamp(x, 0.0, 448.0)
    is_subnormal = x < 0.015625

    subnormal = _round_to_even_nonnegative(x * 512.0)
    subnormal = tl.clamp(subnormal, 0.0, 8.0) * 0.001953125

    bits = x.to(tl.int32, bitcast=True)
    retained_lsb = (bits >> 20) & 1
    rounded_bits = (bits + 0x7FFFF + retained_lsb) & -0x100000
    normal = rounded_bits.to(tl.float32, bitcast=True)
    return tl.where(is_subnormal, subnormal, normal)


@triton.jit
def _quant_dequant_groups(groups, input_global_scale):
    block_amax = tl.max(tl.abs(groups), axis=1).to(tl.float32)
    block_scale = _round_positive_e4m3(
        input_global_scale * (block_amax * (1.0 / 6.0))
    )
    scale_is_zero = block_scale == 0.0
    safe_scale = tl.where(scale_is_zero, 1.0, block_scale)
    multiplier = input_global_scale / safe_scale
    multiplier = tl.where(scale_is_zero, 0.0, multiplier)

    normalized = tl.clamp(
        groups.to(tl.float32) * multiplier[:, None],
        -6.0,
        6.0,
    )
    sign = tl.where(normalized < 0.0, -1.0, 1.0)
    magnitude = tl.abs(normalized)
    rounded = tl.where(magnitude <= 0.25, 0.0, 0.5)
    rounded = tl.where(magnitude >= 0.75, 1.0, rounded)
    rounded = tl.where(magnitude > 1.25, 1.5, rounded)
    rounded = tl.where(magnitude >= 1.75, 2.0, rounded)
    rounded = tl.where(magnitude > 2.5, 3.0, rounded)
    rounded = tl.where(magnitude >= 3.5, 4.0, rounded)
    rounded = tl.where(magnitude > 5.0, 6.0, rounded)

    quantized = rounded * sign
    dequant_scale = block_scale / input_global_scale
    return quantized * dequant_scale[:, None], quantized, block_scale


@triton.jit
def _fixed_scale_qdq_kernel(
    x_ptr,
    input_global_scale_ptr,
    output_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    groups = tl.reshape(x, (BLOCK_SIZE // 16, 16))
    input_global_scale = tl.load(input_global_scale_ptr).to(tl.float32)
    dequantized, _, _ = _quant_dequant_groups(groups, input_global_scale)
    tl.store(
        output_ptr + offsets,
        tl.reshape(dequantized, (BLOCK_SIZE,)),
        mask,
    )


@triton.jit
def _per_row_scale_qdq_kernel(
    x_ptr,
    row_scale_ptr,
    output_ptr,
    num_groups,
    GROUPS_PER_ROW: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    group_ids = (
        tl.program_id(0) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    )
    group_mask = group_ids < num_groups
    element_ids = group_ids[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(x_ptr + element_ids, mask=group_mask[:, None], other=0.0)
    row_ids = group_ids // GROUPS_PER_ROW
    input_global_scale = tl.load(
        row_scale_ptr + row_ids,
        mask=group_mask,
        other=1.0,
    ).to(tl.float32)
    dequantized, _, _ = _quant_dequant_groups(x, input_global_scale)
    tl.store(
        output_ptr + element_ids,
        dequantized,
        mask=group_mask[:, None],
    )


@triton_op("qdq_nvfp4::fixed_scale_qdq_1x16", mutates_args={})
def triton_fixed_scale_qdq(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply fixed-scale 1x16 QDQ to a contiguous CUDA tensor."""
    output = torch.empty_like(x)
    numel = x.numel()
    grid = (triton.cdiv(numel, _KERNEL_BLOCK_SIZE),)
    wrap_triton(_fixed_scale_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=_KERNEL_BLOCK_SIZE,
        num_warps=8,
    )
    return output


@triton_op("qdq_nvfp4::per_row_scale_qdq_1x16", mutates_args={})
def triton_per_row_scale_qdq(
    x: torch.Tensor,
    row_input_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Apply QDQ with one global scale per row of a contiguous 2D tensor."""
    output = torch.empty_like(x)
    num_groups = x.numel() // 16
    groups_per_row = x.shape[1] // 16
    block_groups = _KERNEL_BLOCK_SIZE // 16
    grid = (triton.cdiv(num_groups, block_groups),)
    wrap_triton(_per_row_scale_qdq_kernel)[grid](
        x,
        row_input_global_scale,
        output,
        num_groups,
        GROUPS_PER_ROW=groups_per_row,
        BLOCK_GROUPS=block_groups,
        num_warps=8,
    )
    return output


@triton.jit
def _fixed_scale_qdq_with_params_kernel(
    x_ptr,
    input_global_scale_ptr,
    output_ptr,
    q_ptr,
    block_scale_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    groups = tl.reshape(x, (BLOCK_SIZE // 16, 16))
    input_global_scale = tl.load(input_global_scale_ptr).to(tl.float32)
    dequantized, quantized, block_scale = _quant_dequant_groups(
        groups,
        input_global_scale,
    )
    tl.store(
        output_ptr + offsets,
        tl.reshape(dequantized, (BLOCK_SIZE,)),
        mask,
    )
    tl.store(
        q_ptr + offsets,
        tl.reshape(quantized, (BLOCK_SIZE,)),
        mask,
    )
    group_ids = (
        tl.program_id(0) * (BLOCK_SIZE // 16)
        + tl.arange(0, BLOCK_SIZE // 16)
    )
    tl.store(
        block_scale_ptr + group_ids,
        block_scale,
        mask=group_ids < numel // 16,
    )


@triton.jit
def _per_row_scale_qdq_with_params_kernel(
    x_ptr,
    row_scale_ptr,
    output_ptr,
    q_ptr,
    block_scale_ptr,
    num_groups,
    GROUPS_PER_ROW: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    group_ids = (
        tl.program_id(0) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    )
    group_mask = group_ids < num_groups
    element_ids = group_ids[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(x_ptr + element_ids, mask=group_mask[:, None], other=0.0)
    row_ids = group_ids // GROUPS_PER_ROW
    input_global_scale = tl.load(
        row_scale_ptr + row_ids,
        mask=group_mask,
        other=1.0,
    ).to(tl.float32)
    dequantized, quantized, block_scale = _quant_dequant_groups(
        x,
        input_global_scale,
    )
    tl.store(
        output_ptr + element_ids,
        dequantized,
        mask=group_mask[:, None],
    )
    tl.store(
        q_ptr + element_ids,
        quantized,
        mask=group_mask[:, None],
    )
    tl.store(
        block_scale_ptr + group_ids,
        block_scale,
        mask=group_mask,
    )


@triton_op("qdq_nvfp4::fixed_scale_qdq_with_params_1x16", mutates_args={})
def triton_fixed_scale_qdq_with_params(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return QDQ output, numerical E2M1 Q and E4M3 block scale."""
    output = torch.empty_like(x)
    q = torch.empty_like(x)
    block_scale = torch.empty(
        (*x.shape[:-1], x.shape[-1] // 16),
        dtype=torch.float32,
        device=x.device,
    )
    numel = x.numel()
    grid = (triton.cdiv(numel, _KERNEL_BLOCK_SIZE),)
    wrap_triton(_fixed_scale_qdq_with_params_kernel)[grid](
        x,
        input_global_scale,
        output,
        q,
        block_scale,
        numel,
        BLOCK_SIZE=_KERNEL_BLOCK_SIZE,
        num_warps=8,
    )
    return output, q, block_scale


@triton_op("qdq_nvfp4::per_row_scale_qdq_with_params_1x16", mutates_args={})
def triton_per_row_scale_qdq_with_params(
    x: torch.Tensor,
    row_input_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-row-scale QDQ output, numerical Q and block scale."""
    output = torch.empty_like(x)
    q = torch.empty_like(x)
    block_scale = torch.empty(
        (x.shape[0], x.shape[1] // 16),
        dtype=torch.float32,
        device=x.device,
    )
    num_groups = x.numel() // 16
    groups_per_row = x.shape[1] // 16
    block_groups = _KERNEL_BLOCK_SIZE // 16
    grid = (triton.cdiv(num_groups, block_groups),)
    wrap_triton(_per_row_scale_qdq_with_params_kernel)[grid](
        x,
        row_input_global_scale,
        output,
        q,
        block_scale,
        num_groups,
        GROUPS_PER_ROW=groups_per_row,
        BLOCK_GROUPS=block_groups,
        num_warps=8,
    )
    return output, q, block_scale


def _dynamic_qdq(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().float()
    input_global_scale = 2688.0 / amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    input_global_scale = torch.where(
        amax > 0,
        input_global_scale,
        torch.ones_like(input_global_scale),
    )
    return triton_fixed_scale_qdq(x, input_global_scale)


def _per_expert_dynamic_qdq(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor,
) -> torch.Tensor:
    expert_ends = torch.cumsum(tokens_per_expert, dim=0)
    token_ids = torch.arange(
        x.shape[0],
        device=x.device,
        dtype=expert_ends.dtype,
    )
    token_to_expert = torch.searchsorted(
        expert_ends,
        token_ids,
        right=True,
    )
    token_amax = x.abs().amax(dim=-1).float()
    expert_amax = torch.zeros(
        tokens_per_expert.numel(),
        dtype=torch.float32,
        device=x.device,
    )
    expert_amax.scatter_reduce_(
        0,
        token_to_expert,
        token_amax,
        reduce="amax",
        include_self=True,
    )
    expert_scale = 2688.0 / expert_amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    expert_scale = torch.where(
        expert_amax > 0,
        expert_scale,
        torch.ones_like(expert_scale),
    )
    row_scale = expert_scale[token_to_expert]
    return triton_per_row_scale_qdq(x, row_scale)


def _dynamic_qdq_with_params(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    amax = x.abs().amax().float()
    input_global_scale = 2688.0 / amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    input_global_scale = torch.where(
        amax > 0,
        input_global_scale,
        torch.ones_like(input_global_scale),
    )
    output, q, block_scale = triton_fixed_scale_qdq_with_params(
        x,
        input_global_scale,
    )
    return output, q, block_scale, input_global_scale.reshape(1)


def _per_expert_dynamic_qdq_with_params(
    x: torch.Tensor,
    tokens_per_expert: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    expert_ends = torch.cumsum(tokens_per_expert, dim=0)
    token_ids = torch.arange(
        x.shape[0],
        device=x.device,
        dtype=expert_ends.dtype,
    )
    token_to_expert = torch.searchsorted(
        expert_ends,
        token_ids,
        right=True,
    )
    token_amax = x.abs().amax(dim=-1).float()
    expert_amax = torch.zeros(
        tokens_per_expert.numel(),
        dtype=torch.float32,
        device=x.device,
    )
    expert_amax.scatter_reduce_(
        0,
        token_to_expert,
        token_amax,
        reduce="amax",
        include_self=True,
    )
    expert_scale = 2688.0 / expert_amax.clamp_min(
        torch.finfo(torch.float32).tiny
    )
    expert_scale = torch.where(
        expert_amax > 0,
        expert_scale,
        torch.ones_like(expert_scale),
    )
    row_scale = expert_scale[token_to_expert]
    output, q, block_scale = triton_per_row_scale_qdq_with_params(
        x,
        row_scale,
    )
    return output, q, block_scale, expert_scale


compiled_triton_fixed_scale_qdq = torch.compile(
    triton_fixed_scale_qdq,
    fullgraph=True,
)
compiled_triton_dynamic_qdq = torch.compile(
    _dynamic_qdq,
    fullgraph=True,
)
compiled_triton_per_expert_dynamic_qdq = torch.compile(
    _per_expert_dynamic_qdq,
    fullgraph=True,
)
compiled_triton_dynamic_qdq_with_params = torch.compile(
    _dynamic_qdq_with_params,
    fullgraph=True,
)
compiled_triton_per_expert_dynamic_qdq_with_params = torch.compile(
    _per_expert_dynamic_qdq_with_params,
    fullgraph=True,
)

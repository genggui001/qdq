"""Portable Triton kernels aligned with vLLM's OCP MXFP4 format."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


_KERNEL_ELEMENTS = 4096


@triton.jit
def _mxfp4_quantize_kernel(
    x_ptr,
    packed_ptr,
    scale_ptr,
    outer_dim,
    quant_dim,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_SIZE)
    columns = group * GROUP_SIZE + lanes
    mask = (
        (rows[:, None] < outer_dim)
        & (lanes[None, :] < GROUP_SIZE)
        & (columns[None, :] < quant_dim)
    )
    values = tl.load(
        x_ptr + rows[:, None] * quant_dim + columns[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    absolute = tl.where(mask, tl.abs(values), -1.0)
    max_value = tl.max(absolute, axis=1, keep_dims=True)
    max_bits = max_value.to(tl.int32, bitcast=True)
    rounded_max_bits = (
        (max_bits + 0x200000).to(tl.uint32, bitcast=True) & 0x7F800000
    )
    rounded_exponent = (rounded_max_bits >> 23).to(tl.int32)
    scale_byte = tl.minimum(tl.maximum(rounded_exponent - 2, 0), 254)
    scale_byte = tl.where(rounded_exponent == 255, 254, scale_byte)
    scale_bits = scale_byte.to(tl.uint32) << 23
    scale_bits = tl.where(scale_byte == 0, 0x00400000, scale_bits)
    dequant_scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = tl.where(dequant_scale == 0.0, 0.0, 1.0 / dequant_scale)
    scaled = tl.where(mask, values * quant_scale, 0.0)

    scaled_bits = scaled.to(tl.uint32, bitcast=True)
    signs = scaled_bits & 0x80000000
    exponents = (scaled_bits >> 23) & 0xFF
    mantissas = scaled_bits & 0x7FFFFF
    adjusted_exponents = tl.core.sub(127, exponents + 1, sanitize_overflow=False)
    folded_mantissas = 0x400000 | (mantissas >> 1)
    denormal_mantissas = folded_mantissas >> adjusted_exponents
    denormal_mantissas |= (
        (denormal_mantissas << adjusted_exponents) != folded_mantissas
    ).to(tl.uint32)
    mantissas = tl.where(exponents < 127, denormal_mantissas, mantissas)
    exponents = tl.maximum(exponents, 126) - 126
    rounding_bias = ((mantissas >> 22) & 1) + 0x1FFFFF
    rounded_mantissa = (mantissas + rounding_bias) >> 22
    e2m1_tmp = tl.minimum((exponents << 1) + rounded_mantissa, 0x7)
    codes = ((signs >> 28) | e2m1_tmp).to(tl.uint8)
    codes = tl.reshape(codes, (BLOCK_ROWS, BLOCK_SIZE // 2, 2))
    evens, odds = tl.split(codes)
    packed = evens | (odds << 4)

    packed_lanes = tl.arange(0, BLOCK_SIZE // 2)
    packed_columns = group * (GROUP_SIZE // 2) + packed_lanes
    packed_mask = (
        (rows[:, None] < outer_dim)
        & (packed_lanes[None, :] < GROUP_SIZE // 2)
        & (packed_columns[None, :] < quant_dim // 2)
    )
    tl.store(
        packed_ptr + rows[:, None] * (quant_dim // 2) + packed_columns[None, :],
        packed,
        mask=packed_mask,
    )
    tl.store(
        scale_ptr + rows * num_groups + group,
        tl.reshape((scale_bits >> 23).to(tl.uint8), (BLOCK_ROWS,)),
        mask=rows < outer_dim,
    )


@triton_op("qdq_mxfp4::quantize", mutates_args={})
def triton_mxfp4_quantize(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    quant_dim = x.shape[-1]
    outer_dim = x.numel() // quant_dim
    num_groups = triton.cdiv(quant_dim, group_size)
    block_size = triton.next_power_of_2(group_size)
    block_rows = max(1, _KERNEL_ELEMENTS // block_size)
    outer_shape = x.shape[:-1]
    packed = torch.empty(
        (*outer_shape, quant_dim // 2),
        dtype=torch.uint8,
        device=x.device,
    )
    scale = torch.empty(
        (*outer_shape, num_groups),
        dtype=torch.uint8,
        device=x.device,
    )
    grid = (triton.cdiv(outer_dim, block_rows), num_groups)
    wrap_triton(_mxfp4_quantize_kernel)[grid](
        x,
        packed,
        scale,
        outer_dim,
        quant_dim,
        num_groups,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        num_warps=8,
    )
    return packed, scale


@triton.jit
def _mxfp4_qdq_kernel(
    x_ptr,
    output_ptr,
    outer_dim,
    quant_dim,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """Fuse E8M0 scaling, E2M1 RNE and dequantization in one kernel."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_SIZE)
    columns = group * GROUP_SIZE + lanes
    mask = (
        (rows[:, None] < outer_dim)
        & (lanes[None, :] < GROUP_SIZE)
        & (columns[None, :] < quant_dim)
    )
    offsets = rows[:, None] * quant_dim + columns[None, :]
    input_values = tl.load(
        x_ptr + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    absolute = tl.where(mask, tl.abs(input_values), -1.0)
    max_value = tl.max(absolute, axis=1, keep_dims=True)
    max_bits = max_value.to(tl.int32, bitcast=True)
    rounded_max_bits = (
        (max_bits + 0x200000).to(tl.uint32, bitcast=True) & 0x7F800000
    )
    rounded_exponent = (rounded_max_bits >> 23).to(tl.int32)
    scale_byte = tl.minimum(tl.maximum(rounded_exponent - 2, 0), 254)
    scale_byte = tl.where(rounded_exponent == 255, 254, scale_byte)
    scale_bits = scale_byte.to(tl.uint32) << 23
    scale_bits = tl.where(scale_byte == 0, 0x00400000, scale_bits)
    dequant_scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = tl.where(dequant_scale == 0.0, 0.0, 1.0 / dequant_scale)
    scaled = tl.where(mask, input_values * quant_scale, 0.0)

    scaled_bits = scaled.to(tl.uint32, bitcast=True)
    signs = scaled_bits & 0x80000000
    exponents = (scaled_bits >> 23) & 0xFF
    mantissas = scaled_bits & 0x7FFFFF
    adjusted_exponents = tl.core.sub(127, exponents + 1, sanitize_overflow=False)
    folded_mantissas = 0x400000 | (mantissas >> 1)
    denormal_mantissas = folded_mantissas >> adjusted_exponents
    denormal_mantissas |= (
        (denormal_mantissas << adjusted_exponents) != folded_mantissas
    ).to(tl.uint32)
    mantissas = tl.where(exponents < 127, denormal_mantissas, mantissas)
    exponents = tl.maximum(exponents, 126) - 126
    rounding_bias = ((mantissas >> 22) & 1) + 0x1FFFFF
    rounded_mantissa = (mantissas + rounding_bias) >> 22
    e2m1_tmp = tl.minimum((exponents << 1) + rounded_mantissa, 0x7)
    codes = ((signs >> 28) | e2m1_tmp).to(tl.uint8)

    magnitude_code = codes & 0x07
    magnitude = tl.where(magnitude_code == 0, 0.0, 0.5)
    magnitude = tl.where(magnitude_code == 2, 1.0, magnitude)
    magnitude = tl.where(magnitude_code == 3, 1.5, magnitude)
    magnitude = tl.where(magnitude_code == 4, 2.0, magnitude)
    magnitude = tl.where(magnitude_code == 5, 3.0, magnitude)
    magnitude = tl.where(magnitude_code == 6, 4.0, magnitude)
    magnitude = tl.where(magnitude_code == 7, 6.0, magnitude)
    magnitude_bits = magnitude.to(tl.uint32, bitcast=True)
    sign_bits = (codes & 0x08).to(tl.uint32) << 28
    quantized_values = (
        magnitude_bits | sign_bits
    ).to(tl.float32, bitcast=True)
    tl.store(
        output_ptr + offsets,
        quantized_values * dequant_scale,
        mask=mask,
    )


@triton_op("qdq_mxfp4::quantize_dequantize", mutates_args={})
def triton_mxfp4_qdq(
    x: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Apply MXFP4 QDQ without materializing packed values or scales."""
    quant_dim = x.shape[-1]
    outer_dim = x.numel() // quant_dim
    num_groups = triton.cdiv(quant_dim, group_size)
    block_size = triton.next_power_of_2(group_size)
    block_rows = max(1, _KERNEL_ELEMENTS // block_size)
    output = torch.empty_like(x)
    grid = (triton.cdiv(outer_dim, block_rows), num_groups)
    wrap_triton(_mxfp4_qdq_kernel)[grid](
        x,
        output,
        outer_dim,
        quant_dim,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        num_warps=8,
    )
    return output


@triton.jit
def _mxfp4_qdq_with_params_kernel(
    x_ptr,
    output_ptr,
    q_ptr,
    scale_ptr,
    outer_dim,
    quant_dim,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """Fuse MXFP4 QDQ while retaining numerical Q and E8M0 scale."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_SIZE)
    columns = group * GROUP_SIZE + lanes
    mask = (
        (rows[:, None] < outer_dim)
        & (lanes[None, :] < GROUP_SIZE)
        & (columns[None, :] < quant_dim)
    )
    offsets = rows[:, None] * quant_dim + columns[None, :]
    input_values = tl.load(
        x_ptr + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    absolute = tl.where(mask, tl.abs(input_values), -1.0)
    max_value = tl.max(absolute, axis=1, keep_dims=True)
    max_bits = max_value.to(tl.int32, bitcast=True)
    rounded_max_bits = (
        (max_bits + 0x200000).to(tl.uint32, bitcast=True) & 0x7F800000
    )
    rounded_exponent = (rounded_max_bits >> 23).to(tl.int32)
    scale_byte = tl.minimum(tl.maximum(rounded_exponent - 2, 0), 254)
    scale_byte = tl.where(rounded_exponent == 255, 254, scale_byte)
    scale_bits = scale_byte.to(tl.uint32) << 23
    scale_bits = tl.where(scale_byte == 0, 0x00400000, scale_bits)
    dequant_scale = scale_bits.to(tl.float32, bitcast=True)
    quant_scale = 1.0 / dequant_scale
    scaled = tl.where(mask, input_values * quant_scale, 0.0)

    scaled_bits = scaled.to(tl.uint32, bitcast=True)
    signs = scaled_bits & 0x80000000
    exponents = (scaled_bits >> 23) & 0xFF
    mantissas = scaled_bits & 0x7FFFFF
    adjusted_exponents = tl.core.sub(127, exponents + 1, sanitize_overflow=False)
    folded_mantissas = 0x400000 | (mantissas >> 1)
    denormal_mantissas = folded_mantissas >> adjusted_exponents
    denormal_mantissas |= (
        (denormal_mantissas << adjusted_exponents) != folded_mantissas
    ).to(tl.uint32)
    mantissas = tl.where(exponents < 127, denormal_mantissas, mantissas)
    exponents = tl.maximum(exponents, 126) - 126
    rounding_bias = ((mantissas >> 22) & 1) + 0x1FFFFF
    rounded_mantissa = (mantissas + rounding_bias) >> 22
    e2m1_tmp = tl.minimum((exponents << 1) + rounded_mantissa, 0x7)
    codes = ((signs >> 28) | e2m1_tmp).to(tl.uint8)

    magnitude_code = codes & 0x07
    magnitude = tl.where(magnitude_code == 0, 0.0, 0.5)
    magnitude = tl.where(magnitude_code == 2, 1.0, magnitude)
    magnitude = tl.where(magnitude_code == 3, 1.5, magnitude)
    magnitude = tl.where(magnitude_code == 4, 2.0, magnitude)
    magnitude = tl.where(magnitude_code == 5, 3.0, magnitude)
    magnitude = tl.where(magnitude_code == 6, 4.0, magnitude)
    magnitude = tl.where(magnitude_code == 7, 6.0, magnitude)
    magnitude_bits = magnitude.to(tl.uint32, bitcast=True)
    sign_bits = (codes & 0x08).to(tl.uint32) << 28
    quantized_values = (
        magnitude_bits | sign_bits
    ).to(tl.float32, bitcast=True)

    tl.store(q_ptr + offsets, quantized_values, mask=mask)
    tl.store(
        output_ptr + offsets,
        quantized_values * dequant_scale,
        mask=mask,
    )
    tl.store(
        scale_ptr + rows * num_groups + group,
        tl.reshape(dequant_scale, (BLOCK_ROWS,)),
        mask=rows < outer_dim,
    )


@triton_op("qdq_mxfp4::quantize_dequantize_with_params", mutates_args={})
def triton_mxfp4_qdq_with_params(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return QDQ output, numerical E2M1 Q and numerical E8M0 scale."""
    quant_dim = x.shape[-1]
    outer_dim = x.numel() // quant_dim
    num_groups = triton.cdiv(quant_dim, group_size)
    block_size = triton.next_power_of_2(group_size)
    block_rows = max(1, _KERNEL_ELEMENTS // block_size)
    outer_shape = x.shape[:-1]
    output = torch.empty_like(x)
    q = torch.empty_like(x)
    scale = torch.empty(
        (*outer_shape, num_groups),
        dtype=torch.float32,
        device=x.device,
    )
    grid = (triton.cdiv(outer_dim, block_rows), num_groups)
    wrap_triton(_mxfp4_qdq_with_params_kernel)[grid](
        x,
        output,
        q,
        scale,
        outer_dim,
        quant_dim,
        num_groups,
        GROUP_SIZE=group_size,
        BLOCK_SIZE=block_size,
        BLOCK_ROWS=block_rows,
        num_warps=8,
    )
    return output, q, scale


@triton.jit
def _dequant_mxfp4_kernel(
    packed_ptr,
    scale_ptr,
    output_ptr,
    numel,
    quant_dim,
    packed_dim,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    columns = offsets % quant_dim
    rows = offsets // quant_dim
    packed_columns = columns // 2
    packed = tl.load(
        packed_ptr + rows * packed_dim + packed_columns,
        mask=mask,
        other=0,
    )
    codes = tl.where((columns & 1) == 0, packed & 0x0F, packed >> 4)
    magnitude_code = codes & 0x07
    magnitude = tl.where(magnitude_code == 0, 0.0, 0.5)
    magnitude = tl.where(magnitude_code == 2, 1.0, magnitude)
    magnitude = tl.where(magnitude_code == 3, 1.5, magnitude)
    magnitude = tl.where(magnitude_code == 4, 2.0, magnitude)
    magnitude = tl.where(magnitude_code == 5, 3.0, magnitude)
    magnitude = tl.where(magnitude_code == 6, 4.0, magnitude)
    magnitude = tl.where(magnitude_code == 7, 6.0, magnitude)
    magnitude_bits = magnitude.to(tl.uint32, bitcast=True)
    sign_bits = (codes & 0x08).to(tl.uint32) << 28
    values = (magnitude_bits | sign_bits).to(tl.float32, bitcast=True)

    scale_byte = tl.load(
        scale_ptr + rows * num_groups + columns // GROUP_SIZE,
        mask=mask,
        other=0,
    ).to(tl.uint32)
    scale_bits = scale_byte << 23
    scale_bits = tl.where(scale_byte == 0, 0x00400000, scale_bits)
    scale_bits = tl.where(scale_byte == 255, 0x7FC00000, scale_bits)
    dequant_scale = scale_bits.to(tl.float32, bitcast=True)
    tl.store(output_ptr + offsets, values * dequant_scale, mask=mask)


@triton_op("qdq_mxfp4::dequantize", mutates_args={})
def triton_dequant_mxfp4(
    x: torch.Tensor,
    scale: torch.Tensor,
    float_dtype: torch.dtype,
    group_size: int,
) -> torch.Tensor:
    logical_dim = x.shape[-1] * 2
    output = torch.empty(
        (*x.shape[:-1], logical_dim),
        dtype=float_dtype,
        device=x.device,
    )
    grid = (triton.cdiv(output.numel(), 4096),)
    wrap_triton(_dequant_mxfp4_kernel)[grid](
        x,
        scale,
        output,
        output.numel(),
        logical_dim,
        x.shape[-1],
        scale.shape[-1],
        GROUP_SIZE=group_size,
        BLOCK_SIZE=4096,
        num_warps=8,
    )
    return output


__all__ = [
    "triton_dequant_mxfp4",
    "triton_mxfp4_qdq",
    "triton_mxfp4_qdq_with_params",
    "triton_mxfp4_quantize",
]

#!/usr/bin/env python3
"""Prototype a one-kernel 1x16 QDQ implementation; not package code."""

from __future__ import annotations

import argparse
import statistics

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from qdq.nvfp4._core import (
    NVFP4_BLOCK_SIZE,
    _compiled_nvfp4_qdq_core,
    _compiled_nvfp4_dynamic_qdq_core,
)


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
def _qdq_kernel(
    x_ptr,
    scale_ptr,
    output_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    groups = tl.reshape(x, (BLOCK_SIZE // 16, 16))

    block_amax = tl.max(tl.abs(groups), axis=1).to(tl.float32)
    input_global_scale = tl.load(scale_ptr).to(tl.float32)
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

    dequantized = rounded * sign * (
        block_scale[:, None] / input_global_scale
    )
    tl.store(output_ptr + offsets, tl.reshape(dequantized, (BLOCK_SIZE,)), mask)


@triton_op("nvfp4_qdq_experiment::qdq", mutates_args={})
def triton_qdq(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty_like(x)
    numel = x.numel()
    block_size = 256
    grid = (triton.cdiv(numel, block_size),)
    wrap_triton(_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return output


@triton_op("nvfp4_qdq_experiment::qdq512", mutates_args={})
def triton_qdq512(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty_like(x)
    numel = x.numel()
    block_size = 512
    grid = (triton.cdiv(numel, block_size),)
    wrap_triton(_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return output


@triton_op("nvfp4_qdq_experiment::qdq1024", mutates_args={})
def triton_qdq1024(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty_like(x)
    numel = x.numel()
    block_size = 1024
    grid = (triton.cdiv(numel, block_size),)
    wrap_triton(_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return output


@triton_op("nvfp4_qdq_experiment::qdq2048", mutates_args={})
def triton_qdq2048(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty_like(x)
    numel = x.numel()
    block_size = 2048
    grid = (triton.cdiv(numel, block_size),)
    wrap_triton(_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return output


@triton_op("nvfp4_qdq_experiment::qdq4096", mutates_args={})
def triton_qdq4096(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty_like(x)
    numel = x.numel()
    block_size = 4096
    grid = (triton.cdiv(numel, block_size),)
    wrap_triton(_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return output


@triton_op("nvfp4_qdq_experiment::qdq8192", mutates_args={})
def triton_qdq8192(
    x: torch.Tensor,
    input_global_scale: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty_like(x)
    numel = x.numel()
    block_size = 8192
    grid = (triton.cdiv(numel, block_size),)
    wrap_triton(_qdq_kernel)[grid](
        x,
        input_global_scale,
        output,
        numel,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return output


def _dynamic_triton_qdq(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().float()
    scale = 2688.0 / amax.clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.where(amax > 0, scale, torch.ones_like(scale))
    return triton_qdq(x, scale)


def _dynamic_triton_qdq4096(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().amax().float()
    scale = 2688.0 / amax.clamp_min(torch.finfo(torch.float32).tiny)
    scale = torch.where(amax > 0, scale, torch.ones_like(scale))
    return triton_qdq4096(x, scale)


_compiled_triton_qdq = torch.compile(triton_qdq, fullgraph=True)
_compiled_triton_qdq512 = torch.compile(triton_qdq512, fullgraph=True)
_compiled_triton_qdq1024 = torch.compile(triton_qdq1024, fullgraph=True)
_compiled_triton_qdq2048 = torch.compile(triton_qdq2048, fullgraph=True)
_compiled_triton_qdq4096 = torch.compile(triton_qdq4096, fullgraph=True)
_compiled_triton_qdq8192 = torch.compile(triton_qdq8192, fullgraph=True)
_compiled_dynamic_triton_qdq = torch.compile(
    _dynamic_triton_qdq,
    fullgraph=True,
)
_compiled_dynamic_triton_qdq4096 = torch.compile(
    _dynamic_triton_qdq4096,
    fullgraph=True,
)


def _time_ms(function, iterations: int, repeats: int) -> float:
    for _ in range(20):
        function()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            function()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / iterations)
    return statistics.median(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)

    x = torch.randn(
        args.rows,
        args.hidden,
        device="cuda",
        dtype=dtype,
    )
    scale = torch.tensor(131.0, device="cuda", dtype=torch.float32)
    reference = _compiled_nvfp4_qdq_core(x, scale, NVFP4_BLOCK_SIZE)
    actual = _compiled_triton_qdq(x, scale)
    difference = (actual.float() - reference.float()).abs()
    print(
        "fixed parity:",
        int((actual != reference).sum().item()),
        int((actual.view(torch.uint8) != reference.view(torch.uint8)).sum().item()),
        difference.mean().item(),
        difference.max().item(),
    )

    dynamic_reference = _compiled_nvfp4_dynamic_qdq_core(
        x,
        NVFP4_BLOCK_SIZE,
    )
    dynamic_actual = _compiled_dynamic_triton_qdq(x)
    dynamic_difference = (
        dynamic_actual.float() - dynamic_reference.float()
    ).abs()
    print(
        "dynamic parity:",
        int((dynamic_actual != dynamic_reference).sum().item()),
        int(
            (
                dynamic_actual.view(torch.uint8)
                != dynamic_reference.view(torch.uint8)
            ).sum().item()
        ),
        dynamic_difference.mean().item(),
        dynamic_difference.max().item(),
    )

    cases = {
        "inductor fixed": lambda: _compiled_nvfp4_qdq_core(
            x, scale, NVFP4_BLOCK_SIZE
        ),
        "triton fixed": lambda: _compiled_triton_qdq(x, scale),
        "triton fixed 512": lambda: _compiled_triton_qdq512(x, scale),
        "triton fixed 1024": lambda: _compiled_triton_qdq1024(x, scale),
        "triton fixed 2048": lambda: _compiled_triton_qdq2048(x, scale),
        "triton fixed 4096": lambda: _compiled_triton_qdq4096(x, scale),
        "triton fixed 8192": lambda: _compiled_triton_qdq8192(x, scale),
        "inductor dynamic": lambda: _compiled_nvfp4_dynamic_qdq_core(
            x, NVFP4_BLOCK_SIZE
        ),
        "triton dynamic": lambda: _compiled_dynamic_triton_qdq(x),
        "triton dynamic 4096": lambda: _compiled_dynamic_triton_qdq4096(x),
    }
    for name, function in cases.items():
        print(
            name,
            _time_ms(function, args.iterations, args.repeats),
            "ms",
        )


if __name__ == "__main__":
    main()

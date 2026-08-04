#!/usr/bin/env python3
"""Validate and benchmark the optimized public NVFP4 QDQ STE on CUDA."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable

import torch

from qdq.nvfp4 import fake_nvfp4_quantization_ste
from qdq.nvfp4._core import (
    NVFP4_BLOCK_SIZE,
    _compiled_nvfp4_qdq_core,
    calculate_input_global_scale,
)


def _legacy_dynamic_qdq(x: torch.Tensor) -> torch.Tensor:
    """Pre-optimization scheduling: amax/scale and QDQ are separate graphs."""
    scale = calculate_input_global_scale(x).reshape(())
    return _compiled_nvfp4_qdq_core(
        x,
        scale,
        NVFP4_BLOCK_SIZE,
    )


def _benchmark_ms(
    function: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> tuple[float, float]:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()

    measurements = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            function()
        end.record()
        end.synchronize()
        measurements.append(start.elapsed_time(end) / iterations)
    return statistics.median(measurements), min(measurements)


def _assert_bitwise_equal(
    actual: torch.Tensor,
    expected: torch.Tensor,
    name: str,
) -> None:
    actual_bytes = actual.contiguous().view(torch.uint8)
    expected_bytes = expected.contiguous().view(torch.uint8)
    mismatch_count = int((actual_bytes != expected_bytes).sum().item())
    if mismatch_count:
        difference = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: {mismatch_count}/{actual_bytes.numel()} bytes differ; "
            f"mae={difference.mean().item():.6e}, "
            f"max={difference.max().item():.6e}"
        )
    print(f"{name}: bitwise equal ({actual.numel()} values)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.hidden % NVFP4_BLOCK_SIZE != 0:
        raise ValueError("--hidden must be divisible by 16")

    torch.manual_seed(1234)
    device = torch.device("cuda")
    x = torch.randn(
        args.rows,
        args.hidden,
        dtype=torch.bfloat16,
        device=device,
    )
    fixed_scale = torch.tensor(131.0, dtype=torch.float32, device=device)

    with torch.no_grad():
        fixed_reference = _compiled_nvfp4_qdq_core(
            x,
            fixed_scale,
            NVFP4_BLOCK_SIZE,
        )
        fixed_optimized = fake_nvfp4_quantization_ste(
            x,
            input_global_scale=fixed_scale,
        )
        dynamic_reference = _legacy_dynamic_qdq(x)
        dynamic_optimized = fake_nvfp4_quantization_ste(x)
    _assert_bitwise_equal(fixed_optimized, fixed_reference, "fixed scale")
    _assert_bitwise_equal(dynamic_optimized, dynamic_reference, "dynamic amax")

    x_grad = x.detach().requires_grad_(True)
    upstream = torch.randn_like(x_grad)
    for kwargs in ({"input_global_scale": fixed_scale}, {}):
        x_grad.grad = None
        output = fake_nvfp4_quantization_ste(x_grad, **kwargs)
        output.backward(upstream)
        assert x_grad.grad is not None
        _assert_bitwise_equal(x_grad.grad, upstream, f"STE gradient {kwargs}")

    cases = {
        "optimized fixed Python scale": lambda: fake_nvfp4_quantization_ste(
            x,
            input_global_scale=131.0,
        ),
        "optimized fixed CUDA scale": lambda: fake_nvfp4_quantization_ste(
            x,
            input_global_scale=fixed_scale,
        ),
        "optimized dynamic amax": lambda: fake_nvfp4_quantization_ste(x),
        "legacy fixed Inductor": lambda: _compiled_nvfp4_qdq_core(
            x,
            fixed_scale,
            NVFP4_BLOCK_SIZE,
        ),
        "legacy dynamic scheduling": lambda: _legacy_dynamic_qdq(x),
        "optimized fixed training": lambda: fake_nvfp4_quantization_ste(
            x_grad,
            input_global_scale=fixed_scale,
        ),
        "optimized dynamic training": lambda: fake_nvfp4_quantization_ste(
            x_grad,
        ),
    }

    print(
        f"device={torch.cuda.get_device_name(device)!r}, "
        f"shape={tuple(x.shape)}, dtype={x.dtype}"
    )
    for name, function in cases.items():
        median_ms, best_ms = _benchmark_ms(
            function,
            warmup=args.warmup,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        print(f"{name:30s} median={median_ms:.6f} ms best={best_ms:.6f} ms")


if __name__ == "__main__":
    main()

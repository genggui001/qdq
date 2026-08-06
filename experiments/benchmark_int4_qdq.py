#!/usr/bin/env python3
"""Validate and benchmark the fused INT4 QDQ path on CUDA."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable

import torch

from qdq.int4 import fake_int4_quantization_ste
from qdq.int4._core import _int4_qdq_eager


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
    mismatch = actual.view(torch.uint8) != expected.view(torch.uint8)
    mismatch_count = int(mismatch.sum().item())
    if mismatch_count:
        difference = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: {mismatch_count}/{mismatch.numel()} bytes differ; "
            f"mae={difference.mean().item():.6e}, "
            f"max={difference.max().item():.6e}"
        )
    print(f"{name}: bitwise equal ({actual.numel()} values)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.hidden % args.group_size != 0:
        raise ValueError("--hidden must be divisible by --group-size")

    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(1234)
    x = torch.randn(
        args.rows,
        args.hidden,
        dtype=dtype,
        device=device,
    )

    with torch.inference_mode():
        reference = _int4_qdq_eager(x, args.group_size)
        optimized = fake_int4_quantization_ste(x, args.group_size)
    _assert_bitwise_equal(optimized, reference, "fused INT4 QDQ")

    gradient_input = x[: min(args.rows, 1024)].detach().requires_grad_(True)
    upstream = torch.randn_like(gradient_input)
    fake_int4_quantization_ste(
        gradient_input,
        args.group_size,
    ).backward(upstream)
    if gradient_input.grad is None:
        raise AssertionError("STE did not produce an input gradient")
    _assert_bitwise_equal(gradient_input.grad, upstream, "STE gradient")

    cases = {
        "original PyTorch eager": lambda: _int4_qdq_eager(
            x,
            args.group_size,
        ),
        "fused public STE": lambda: fake_int4_quantization_ste(
            x,
            args.group_size,
        ),
    }
    print(
        f"device={torch.cuda.get_device_name(device)!r}, "
        f"shape={tuple(x.shape)}, dtype={x.dtype}, "
        f"group_size={args.group_size}"
    )
    results = {}
    for name, function in cases.items():
        median_ms, best_ms = _benchmark_ms(
            function,
            warmup=args.warmup,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        results[name] = median_ms
        print(f"{name:24s} median={median_ms:.6f} ms best={best_ms:.6f} ms")
    print(
        "speedup="
        f"{results['original PyTorch eager'] / results['fused public STE']:.3f}x"
    )


if __name__ == "__main__":
    main()

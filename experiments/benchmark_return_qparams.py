#!/usr/bin/env python3
"""Benchmark the cost of materializing numerical Q and scale metadata."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable

import torch

from qdq.fp8_e4m3 import fake_fp8_e4m3_quantization_ste
from qdq.int4 import fake_int4_quantization_ste
from qdq.mxfp4 import fake_mxfp4_quantization_ste
from qdq.nvfp4 import fake_nvfp4_quantization_ste


def _benchmark(
    operation: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> float:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return statistics.median(samples)


def _run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA")
    if args.hidden % 128 != 0:
        raise ValueError("--hidden must be divisible by 128")
    if args.experts <= 0 or args.experts > args.rows:
        raise ValueError("--experts must be in [1, rows]")

    torch.manual_seed(args.seed)
    x = torch.randn(
        args.rows,
        args.hidden,
        device=device,
        dtype=torch.bfloat16,
    )
    base_count, remainder = divmod(args.rows, args.experts)
    counts = torch.full(
        (args.experts,),
        base_count,
        dtype=torch.int64,
        device=device,
    )
    counts[:remainder] += 1

    cases: list[
        tuple[str, Callable[[bool], object]]
    ] = [
        (
            "FP8 E4M3 per-token",
            lambda returned: fake_fp8_e4m3_quantization_ste(
                x,
                per_token=True,
                return_qparams=returned,
            ),
        ),
        (
            "INT4 group-128",
            lambda returned: fake_int4_quantization_ste(
                x,
                128,
                return_qparams=returned,
            ),
        ),
        (
            "MXFP4 group-32",
            lambda returned: fake_mxfp4_quantization_ste(
                x,
                32,
                return_qparams=returned,
            ),
        ),
        (
            "MXFP4 group-128",
            lambda returned: fake_mxfp4_quantization_ste(
                x,
                128,
                return_qparams=returned,
            ),
        ),
        (
            "NVFP4 fixed global scale",
            lambda returned: fake_nvfp4_quantization_ste(
                x,
                input_global_scale=131.0,
                return_qparams=returned,
            ),
        ),
        (
            "NVFP4 dynamic global amax",
            lambda returned: fake_nvfp4_quantization_ste(
                x,
                return_qparams=returned,
            ),
        ),
        (
            "NVFP4 per-expert global amax",
            lambda returned: fake_nvfp4_quantization_ste(
                x,
                tokens_per_expert=counts,
                return_qparams=returned,
            ),
        ),
    ]

    rows: list[tuple[str, float, float, float]] = []
    with torch.inference_mode():
        for name, operation in cases:
            default_ms = _benchmark(
                lambda op=operation: op(False),
                warmup=args.warmup,
                iterations=args.iterations,
                repeats=args.repeats,
            )
            returned_ms = _benchmark(
                lambda op=operation: op(True),
                warmup=args.warmup,
                iterations=args.iterations,
                repeats=args.repeats,
            )
            rows.append(
                (name, default_ms, returned_ms, returned_ms / default_ms)
            )

    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"shape: [{args.rows}, {args.hidden}], dtype: bfloat16")
    print("\n| 方法 | 默认 QDQ (ms) | 返回 Q/scale (ms) | 耗时倍率 |")
    print("|---|---:|---:|---:|")
    for name, default_ms, returned_ms, ratio in rows:
        print(
            f"| {name} | {default_ms:.6f} | {returned_ms:.6f} | "
            f"{ratio:.3f}× |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260902)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()

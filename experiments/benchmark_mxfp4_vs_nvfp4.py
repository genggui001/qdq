#!/usr/bin/env python3
"""Benchmark fake MXFP4 QDQ against fake NVFP4 QDQ and print Markdown."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable

import torch

from qdq.mxfp4 import fake_mxfp4_quantization_ste
from qdq.mxfp4._core import _dequant_mxfp4, mxfp4_quantize
from qdq.nvfp4 import fake_nvfp4_quantization_ste


def _skewed_counts(tokens: int, experts: int) -> list[int]:
    active = max(1, experts * 3 // 4)
    weights = torch.arange(active, 0, -1, dtype=torch.float64)
    counts = torch.floor(weights * (tokens / float(weights.sum()))).to(torch.int64)
    counts[: tokens - int(counts.sum())] += 1
    return counts.tolist() + [0] * (experts - active)


Case = tuple[str, str, int, Callable[[], torch.Tensor]]
Measurement = tuple[str, str, int, float, float]


def _benchmark_cases(
    cases: list[Case],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> list[Measurement]:
    for _ in range(warmup):
        for _, _, _, function in cases:
            function()
    torch.cuda.synchronize()
    samples: list[list[float]] = [[] for _ in cases]
    for repeat in range(repeats):
        # Rotate case order so clock/thermal drift cannot systematically favor
        # one quantizer. Each case still uses one contiguous CUDA-event window.
        order = list(range(len(cases)))
        shift = repeat % len(cases)
        order = order[shift:] + order[:shift]
        for index in order:
            function = cases[index][3]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                function()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) / iterations)

    measurements = []
    for case, case_samples in zip(cases, samples, strict=True):
        name, scale_scope, group_size, _ = case
        elapsed_ms = statistics.median(case_samples)
        measurements.append(
            (name, scale_scope, group_size, elapsed_ms, 0.0)
        )
    return measurements


def _print_table(
    title: str,
    measurements: list[Measurement],
    *,
    numel: int,
) -> None:
    nvfp4_ms = measurements[-1][3]

    print(f"## {title}\n")
    print("| 方法 | scale 范围 | group_size | 延迟 (ms) | 有效带宽 (GB/s) | 相对 NVFP4 |")
    print("|---|---|---:|---:|---:|---:|")
    for name, scale_scope, group_size, elapsed_ms, _ in measurements:
        effective_gbps = numel * 4 / elapsed_ms / 1.0e6
        print(
            f"| {name} | {scale_scope} | {group_size} | {elapsed_ms:.6f} | "
            f"{effective_gbps:.2f} | {nvfp4_ms / elapsed_ms:.3f}× |"
        )
    print()


def _two_pass_mxfp4_qdq(x: torch.Tensor, group_size: int) -> torch.Tensor:
    packed, scale = mxfp4_quantize(x, group_size)
    return _dequant_mxfp4(packed, scale, x.dtype, group_size)


def _print_fusion_table(measurements: list[Measurement]) -> None:
    print("## MXFP4 融合 QDQ 加速\n")
    print("| group_size | two-pass quant + dequant (ms) | fused QDQ (ms) | 加速比 |")
    print("|---:|---:|---:|---:|")
    for index in range(0, len(measurements), 2):
        two_pass = measurements[index]
        fused = measurements[index + 1]
        print(
            f"| {two_pass[2]} | {two_pass[3]:.6f} | {fused[3]:.6f} | "
            f"{two_pass[3] / fused[3]:.3f}× |"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.tokens <= 0 or args.hidden <= 0 or args.experts <= 0:
        raise ValueError("tokens, hidden and experts must be positive")
    if args.hidden % 128:
        raise ValueError("--hidden must be divisible by 128")

    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(2026)
    x = torch.randn(
        args.tokens,
        args.hidden,
        dtype=dtype,
        device=device,
    )
    counts = _skewed_counts(args.tokens, args.experts)
    counts_cuda = torch.tensor(counts, dtype=torch.int64, device=device)

    print("# fake MXFP4 与 fake NVFP4 QDQ 性能对比\n")
    print(f"- GPU：`{torch.cuda.get_device_name(device)}`")
    print(f"- PyTorch：`{torch.__version__}`")
    print(f"- 输入：`[{args.tokens}, {args.hidden}]`，`{dtype}`")
    print(
        f"- 测量：warmup={args.warmup}，iterations={args.iterations}，"
        f"repeats={args.repeats}，CUDA Event median"
    )
    print(
        f"- MoE：{args.experts} experts，其中 "
        f"{sum(count == 0 for count in counts)} 个空 expert，非均匀路由\n"
    )

    with torch.inference_mode():
        fusion_cases: list[Case] = [
            (
                "MXFP4 two-pass quant + dequant",
                "逐行 E8M0 block",
                32,
                lambda: _two_pass_mxfp4_qdq(x, 32),
            ),
            (
                "MXFP4 fused QDQ",
                "逐行 E8M0 block",
                32,
                lambda: fake_mxfp4_quantization_ste(x, group_size=32),
            ),
            (
                "MXFP4 two-pass quant + dequant",
                "逐行 E8M0 block",
                128,
                lambda: _two_pass_mxfp4_qdq(x, 128),
            ),
            (
                "MXFP4 fused QDQ",
                "逐行 E8M0 block",
                128,
                lambda: fake_mxfp4_quantization_ste(x, group_size=128),
            ),
        ]
        ordinary_cases: list[Case] = [
            (
                "fake_mxfp4_quantization_ste",
                "逐行 E8M0 block",
                32,
                lambda: fake_mxfp4_quantization_ste(x, group_size=32),
            ),
            (
                "fake_mxfp4_quantization_ste",
                "逐行 E8M0 block",
                128,
                lambda: fake_mxfp4_quantization_ste(x, group_size=128),
            ),
            (
                "fake_nvfp4_quantization_ste",
                "tensor-wide 动态 global amax + FP8 block",
                16,
                lambda: fake_nvfp4_quantization_ste(x, group_size=16),
            ),
        ]
        moe_cases: list[Case] = [
            (
                "fake_mxfp4_quantization_ste",
                "逐行 E8M0 block；expert 边界不影响数值",
                32,
                lambda: fake_mxfp4_quantization_ste(
                    x,
                    group_size=32,
                    tokens_per_expert=counts_cuda,
                ),
            ),
            (
                "fake_mxfp4_quantization_ste",
                "逐行 E8M0 block；expert 边界不影响数值",
                128,
                lambda: fake_mxfp4_quantization_ste(
                    x,
                    group_size=128,
                    tokens_per_expert=counts_cuda,
                ),
            ),
            (
                "fake_nvfp4_quantization_ste",
                "每 expert 动态 global amax + FP8 block",
                16,
                lambda: fake_nvfp4_quantization_ste(
                    x,
                    group_size=16,
                    tokens_per_expert=counts_cuda,
                ),
            ),
        ]
        all_measurements = _benchmark_cases(
            fusion_cases + ordinary_cases + moe_cases,
            warmup=args.warmup,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        fusion_end = len(fusion_cases)
        ordinary_end = fusion_end + len(ordinary_cases)
        _print_fusion_table(all_measurements[:fusion_end])
        _print_table(
            "普通动态 QDQ",
            all_measurements[fusion_end:ordinary_end],
            numel=x.numel(),
        )
        _print_table(
            "MoE tokens_per_expert QDQ",
            all_measurements[ordinary_end:],
            numel=x.numel(),
        )

    print(
        "> 有效带宽仅按 BF16/FP16 输入和输出各读取/写入一次（4 bytes/value）"
        "计算，不包含量化临时张量流量。两种格式的 scale 语义不同，表格用于比较"
        "当前 fake-QDQ 实现速度，不表示量化数值等价。"
    )


if __name__ == "__main__":
    main()

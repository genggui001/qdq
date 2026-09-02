#!/usr/bin/env python3
"""Validate and benchmark MXFP4 per-expert QDQ without split/cat."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable, Sequence

import torch

from qdq.mxfp4 import fake_mxfp4_quantization_ste


def _skewed_counts(tokens: int, experts: int) -> list[int]:
    """Build deterministic skewed routing with empty experts."""
    active = max(1, experts * 3 // 4)
    weights = torch.arange(active, 0, -1, dtype=torch.float64)
    raw = weights * (tokens / float(weights.sum()))
    counts = torch.floor(raw).to(torch.int64)
    remainder = tokens - int(counts.sum())
    counts[:remainder] += 1
    return counts.tolist() + [0] * (experts - active)


def _explicit_split_qdq_cat(
    x: torch.Tensor,
    counts: Sequence[int],
    group_size: int,
) -> torch.Tensor:
    chunks = torch.split(x, counts, dim=0)
    outputs = [
        fake_mxfp4_quantization_ste(chunk, group_size=group_size)
        if chunk.numel()
        else chunk
        for chunk in chunks
    ]
    return torch.cat(outputs, dim=0)


def _raw_mismatches(actual: torch.Tensor, expected: torch.Tensor) -> int:
    actual_bytes = actual.contiguous().view(torch.uint8)
    expected_bytes = expected.contiguous().view(torch.uint8)
    return int((actual_bytes != expected_bytes).sum().item())


def _benchmark_ms(
    function: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iterations: int,
) -> float:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    measurements = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        measurements.append(start.elapsed_time(end))
    return statistics.median(measurements)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.tokens <= 0 or args.hidden <= 0 or args.experts <= 0:
        raise ValueError("tokens, hidden and experts must be positive")
    if args.hidden % 2:
        raise ValueError("--hidden must be even")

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

    with torch.no_grad():
        expected = _explicit_split_qdq_cat(x, counts, args.group_size)
        actual_cuda = fake_mxfp4_quantization_ste(
            x,
            group_size=args.group_size,
            tokens_per_expert=counts_cuda,
        )
        actual_python = fake_mxfp4_quantization_ste(
            x,
            group_size=args.group_size,
            tokens_per_expert=counts,
        )
    cuda_mismatches = _raw_mismatches(actual_cuda, expected)
    python_mismatches = _raw_mismatches(actual_python, expected)

    x_grad = x.detach().requires_grad_(True)
    upstream = torch.randn_like(x_grad)
    fake_mxfp4_quantization_ste(
        x_grad,
        group_size=args.group_size,
        tokens_per_expert=counts_cuda,
    ).backward(upstream)
    gradient_mismatches = _raw_mismatches(x_grad.grad, upstream)

    cases = {
        "explicit split/QDQ/cat": lambda: _explicit_split_qdq_cat(
            x,
            counts,
            args.group_size,
        ),
        "single call (CUDA counts)": lambda: fake_mxfp4_quantization_ste(
            x,
            group_size=args.group_size,
            tokens_per_expert=counts_cuda,
        ),
        "single call (Python counts)": lambda: fake_mxfp4_quantization_ste(
            x,
            group_size=args.group_size,
            tokens_per_expert=counts,
        ),
    }

    print(
        f"device={torch.cuda.get_device_name(device)!r}, shape={tuple(x.shape)}, "
        f"dtype={dtype}, group_size={args.group_size}, experts={args.experts}, "
        f"empty_experts={sum(count == 0 for count in counts)}"
    )
    print(
        f"forward mismatch: CUDA counts={cuda_mismatches}, "
        f"Python counts={python_mismatches}, gradient={gradient_mismatches}"
    )
    if cuda_mismatches or python_mismatches or gradient_mismatches:
        raise SystemExit("FAILED: per-expert outputs differ")
    for name, function in cases.items():
        elapsed = _benchmark_ms(
            function,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        print(f"{name:28s} median={elapsed:.6f} ms")


if __name__ == "__main__":
    main()

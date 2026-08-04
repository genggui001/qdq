#!/usr/bin/env python3
"""Benchmark fused per-expert NVFP4 QDQ against split/loop/cat."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable, Sequence

import torch

from qdq.nvfp4 import fake_nvfp4_quantization_ste


def _legacy_split_loop_cat(
    x: torch.Tensor,
    counts: Sequence[int],
) -> torch.Tensor:
    chunks = torch.split(x, counts, dim=0)
    outputs = [
        fake_nvfp4_quantization_ste(chunk) if chunk.numel() else chunk
        for chunk in chunks
    ]
    return torch.cat(outputs, dim=0)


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


def _assert_raw_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual_bytes = actual.contiguous().view(torch.uint8)
    expected_bytes = expected.contiguous().view(torch.uint8)
    mismatches = int((actual_bytes != expected_bytes).sum().item())
    if mismatches:
        difference = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"raw mismatches={mismatches}/{actual_bytes.numel()}, "
            f"mae={difference.mean().item():.6e}, "
            f"max={difference.max().item():.6e}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.hidden % 16:
        raise ValueError("--hidden must be divisible by 16")

    torch.manual_seed(1234)
    device = torch.device("cuda")
    x = torch.randn(
        args.tokens,
        args.hidden,
        dtype=torch.bfloat16,
        device=device,
    )

    # Balanced counts are a favorable lower bound for the legacy loop because
    # all nonempty chunks share one compiled shape.
    quotient, remainder = divmod(args.tokens, args.experts)
    counts_list = [
        quotient + (1 if expert < remainder else 0)
        for expert in range(args.experts)
    ]
    counts_cuda = torch.tensor(counts_list, dtype=torch.int64, device=device)

    with torch.no_grad():
        legacy = _legacy_split_loop_cat(x, counts_list)
        fused = fake_nvfp4_quantization_ste(
            x,
            tokens_per_expert=counts_cuda,
        )
    _assert_raw_equal(fused, legacy)
    print(f"forward raw parity: {x.numel()} values are bitwise equal")

    x_grad = x.detach().requires_grad_(True)
    upstream = torch.randn_like(x_grad)
    output = fake_nvfp4_quantization_ste(
        x_grad,
        tokens_per_expert=counts_cuda,
    )
    output.backward(upstream)
    assert x_grad.grad is not None
    _assert_raw_equal(x_grad.grad, upstream)
    print(f"STE gradient parity: {x.numel()} values are bitwise equal")

    def forward_backward(
        function: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        x_grad.grad = None
        result = function()
        result.backward(upstream)
        assert x_grad.grad is not None
        return x_grad.grad

    cases = {
        "legacy split/loop/cat": lambda: _legacy_split_loop_cat(
            x,
            counts_list,
        ),
        "fused (CUDA counts)": lambda: fake_nvfp4_quantization_ste(
            x,
            tokens_per_expert=counts_cuda,
        ),
        "fused (Python counts)": lambda: fake_nvfp4_quantization_ste(
            x,
            tokens_per_expert=counts_list,
        ),
        "fused training forward": lambda: fake_nvfp4_quantization_ste(
            x_grad,
            tokens_per_expert=counts_cuda,
        ),
    }

    print(
        f"device={torch.cuda.get_device_name(device)!r}, "
        f"shape={tuple(x.shape)}, experts={args.experts}, dtype={x.dtype}"
    )
    for name, function in cases.items():
        median_ms, best_ms = _benchmark_ms(
            function,
            warmup=args.warmup,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        print(f"{name:28s} median={median_ms:.6f} ms best={best_ms:.6f} ms")

    training_cases = {
        "legacy forward + backward": lambda: forward_backward(
            lambda: _legacy_split_loop_cat(x_grad, counts_list)
        ),
        "fused forward + backward": lambda: forward_backward(
            lambda: fake_nvfp4_quantization_ste(
                x_grad,
                tokens_per_expert=counts_cuda,
            )
        ),
    }
    for name, function in training_cases.items():
        median_ms, best_ms = _benchmark_ms(
            function,
            warmup=args.warmup,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        print(f"{name:28s} median={median_ms:.6f} ms best={best_ms:.6f} ms")


if __name__ == "__main__":
    main()

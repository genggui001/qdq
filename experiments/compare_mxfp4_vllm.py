#!/usr/bin/env python3
"""Compare qdq MXFP4 quantization and dequantization with installed vLLM."""

from __future__ import annotations

import argparse

import torch

from qdq.mxfp4 import fake_mxfp4_quantization_ste
from qdq.mxfp4._core import _dequant_mxfp4, mxfp4_quantize
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    _dequant_mxfp4 as vllm_dequant_mxfp4,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    mxfp4_quantize as vllm_mxfp4_quantize,
)


def _mismatch_count(actual: torch.Tensor, expected: torch.Tensor) -> int:
    return int((actual.view(torch.uint8) != expected.view(torch.uint8)).sum().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.hidden % 2 != 0:
        raise ValueError("--hidden must be divisible by 2")

    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    x = torch.randn(args.rows, args.hidden, device="cuda", dtype=dtype)

    actual_packed, actual_scale = mxfp4_quantize(x, args.group_size)
    if args.group_size != 32:
        raise ValueError(
            "Direct vLLM alignment comparison requires --group-size 32; "
            "other group sizes are qdq extensions"
        )
    expected_packed, expected_scale = vllm_mxfp4_quantize(x)
    packed_mismatch = _mismatch_count(actual_packed, expected_packed)
    scale_mismatch = _mismatch_count(actual_scale, expected_scale)
    print(f"device: {torch.cuda.get_device_name()}")
    print(f"shape: {tuple(x.shape)}, dtype: {x.dtype}")
    print(f"packed E2M1 byte mismatch: {packed_mismatch}/{actual_packed.numel()}")
    print(f"E8M0 scale byte mismatch: {scale_mismatch}/{actual_scale.numel()}")

    actual_dequant = _dequant_mxfp4(
        actual_packed,
        actual_scale,
        dtype,
        args.group_size,
    )
    try:
        expected_dequant = vllm_dequant_mxfp4(
            expected_packed,
            expected_scale,
            dtype,
        )
    except ImportError as error:
        expected_dequant = None
        print(f"vLLM dequant comparison skipped: {error}")
    if expected_dequant is not None:
        dequant_mismatch = _mismatch_count(actual_dequant, expected_dequant)
        print(f"dequant byte mismatch: {dequant_mismatch}/{actual_dequant.numel() * 2}")
        if dequant_mismatch:
            raise SystemExit("FAILED: dequant outputs differ")

    fake_output = fake_mxfp4_quantization_ste(x, group_size=args.group_size)
    fake_mismatch = _mismatch_count(fake_output, actual_dequant)
    print(f"fake STE forward byte mismatch: {fake_mismatch}/{fake_output.numel() * 2}")
    if packed_mismatch or scale_mismatch or fake_mismatch:
        raise SystemExit("FAILED: MXFP4 implementations differ")
    print("PASSED: MXFP4 outputs are aligned.")


if __name__ == "__main__":
    main()

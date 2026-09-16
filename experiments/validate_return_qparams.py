#!/usr/bin/env python3
"""Validate materialized numerical Q/scales on CUDA without pytest."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable

import torch

from qdq import QDQResult
from qdq.fp8_e4m3 import fake_fp8_e4m3_quantization_ste
from qdq.int4 import fake_int4_quantization_ste
from qdq.mxfp4 import fake_mxfp4_quantization_ste
from qdq.nvfp4 import fake_nvfp4_quantization_ste


def _raw_mismatch(left: torch.Tensor, right: torch.Tensor) -> int:
    if left.shape != right.shape or left.dtype != right.dtype:
        raise AssertionError(
            f"shape/dtype mismatch: {left.shape}/{left.dtype} != "
            f"{right.shape}/{right.dtype}"
        )
    return int((left.view(torch.uint8) != right.view(torch.uint8)).sum().item())


def _check_ste(
    operation: Callable[[torch.Tensor], QDQResult],
    *,
    device: torch.device,
) -> bool:
    x = torch.randn(
        8,
        128,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    upstream = torch.randn_like(x)
    result = operation(x)
    result.output.backward(upstream)
    return (
        x.grad is not None
        and _raw_mismatch(x.grad, upstream) == 0
        and not result.q.requires_grad
        and not result.scale.requires_grad
        and (
            result.global_scale is None
            or not result.global_scale.requires_grad
        )
    )


def _record(
    rows: list[tuple[str, int, int, str, str, bool]],
    name: str,
    expected: torch.Tensor,
    result: QDQResult,
    reconstructed: torch.Tensor,
    ste_ok: bool,
) -> None:
    default_mismatch = _raw_mismatch(result.output, expected)
    reconstruction_mismatch = _raw_mismatch(result.output, reconstructed)
    rows.append(
        (
            name,
            default_mismatch,
            reconstruction_mismatch,
            str(result.q.dtype).removeprefix("torch."),
            str(tuple(result.scale.shape)),
            ste_ok,
        )
    )
    if default_mismatch or reconstruction_mismatch or not ste_ok:
        raise AssertionError(
            f"{name} failed: default={default_mismatch}, "
            f"reconstruction={reconstruction_mismatch}, STE={ste_ok}"
        )


def _run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This validation requires a CUDA device")
    if args.hidden % 128 != 0:
        raise ValueError("--hidden must be divisible by 128")
    torch.manual_seed(args.seed)
    rows: list[tuple[str, int, int, str, str, bool]] = []

    regular_rows = max(args.rows, 256)
    x = torch.randn(
        regular_rows,
        args.hidden,
        device=device,
        dtype=torch.bfloat16,
    )

    for per_token in (False, True):
        expected = fake_fp8_e4m3_quantization_ste(x, per_token=per_token)
        result = fake_fp8_e4m3_quantization_ste(
            x,
            per_token=per_token,
            return_qparams=True,
        )
        reconstructed = (result.q.float() * result.scale).to(x.dtype)
        label = "FP8 E4M3 per-token" if per_token else "FP8 E4M3 per-tensor"
        _record(
            rows,
            label,
            expected,
            result,
            reconstructed,
            _check_ste(
                lambda value, pt=per_token: fake_fp8_e4m3_quantization_ste(
                    value,
                    per_token=pt,
                    return_qparams=True,
                ),
                device=device,
            ),
        )

    token_group = 128
    expected = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
    )
    result = fake_fp8_e4m3_quantization_ste(
        x,
        per_token=True,
        token_group=token_group,
        return_qparams=True,
    )
    reconstructed = (
        result.q.unflatten(-1, (args.hidden // token_group, token_group)).float()
        * result.scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    _record(
        rows,
        "FP8 E4M3 token-group-128",
        expected,
        result,
        reconstructed,
        _check_ste(
            lambda value: fake_fp8_e4m3_quantization_ste(
                value,
                per_token=True,
                token_group=token_group,
                return_qparams=True,
            ),
            device=device,
        ),
    )

    for group_size in (16, 128):
        expected = fake_int4_quantization_ste(x, group_size)
        result = fake_int4_quantization_ste(
            x,
            group_size,
            return_qparams=True,
        )
        reconstructed = (
            result.q.unflatten(
                -1,
                (args.hidden // group_size, group_size),
            )
            * result.scale.unsqueeze(-1)
        ).flatten(-2)
        _record(
            rows,
            f"INT4 group-{group_size}",
            expected,
            result,
            reconstructed,
            _check_ste(
                lambda value, gs=group_size: fake_int4_quantization_ste(
                    value,
                    gs,
                    return_qparams=True,
                ),
                device=device,
            ),
        )

    for group_size in (32, 128):
        expected = fake_mxfp4_quantization_ste(x, group_size)
        result = fake_mxfp4_quantization_ste(
            x,
            group_size,
            return_qparams=True,
        )
        expanded_scale = torch.repeat_interleave(
            result.scale,
            group_size,
            dim=-1,
        )[..., : args.hidden]
        reconstructed = (result.q.float() * expanded_scale).to(x.dtype)
        _record(
            rows,
            f"MXFP4 group-{group_size}",
            expected,
            result,
            reconstructed,
            _check_ste(
                lambda value, gs=group_size: fake_mxfp4_quantization_ste(
                    value,
                    gs,
                    return_qparams=True,
                ),
                device=device,
            ),
        )

    expected = fake_nvfp4_quantization_ste(x, input_global_scale=131.0)
    result = fake_nvfp4_quantization_ste(
        x,
        input_global_scale=131.0,
        return_qparams=True,
    )
    effective_scale = result.scale / result.global_scale.reshape(1, 1)
    reconstructed = (
        result.q.float().unflatten(-1, (args.hidden // 16, 16))
        * effective_scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    _record(
        rows,
        "NVFP4 fixed global scale",
        expected,
        result,
        reconstructed,
        _check_ste(
            lambda value: fake_nvfp4_quantization_ste(
                value,
                input_global_scale=131.0,
                return_qparams=True,
            ),
            device=device,
        ),
    )

    # NVFP4's measured dynamic Triton fast path starts at 2**23 values.
    dynamic_rows = max(regular_rows, math.ceil((1 << 23) / args.hidden))
    dynamic_x = torch.randn(
        dynamic_rows,
        args.hidden,
        device=device,
        dtype=torch.bfloat16,
    )
    expected = fake_nvfp4_quantization_ste(dynamic_x)
    result = fake_nvfp4_quantization_ste(dynamic_x, return_qparams=True)
    effective_scale = result.scale / result.global_scale.reshape(1, 1)
    reconstructed = (
        result.q.float().unflatten(-1, (args.hidden // 16, 16))
        * effective_scale.unsqueeze(-1)
    ).flatten(-2).to(dynamic_x.dtype)
    _record(
        rows,
        "NVFP4 dynamic global amax",
        expected,
        result,
        reconstructed,
        _check_ste(
            lambda value: fake_nvfp4_quantization_ste(
                value,
                return_qparams=True,
            ),
            device=device,
        ),
    )
    del dynamic_x, expected, result, reconstructed

    expert_counts = [regular_rows // 4, 0, regular_rows // 2]
    expert_counts.append(regular_rows - sum(expert_counts))
    expected = fake_nvfp4_quantization_ste(
        x,
        tokens_per_expert=expert_counts,
    )
    result = fake_nvfp4_quantization_ste(
        x,
        tokens_per_expert=expert_counts,
        return_qparams=True,
    )
    token_counts = torch.tensor(expert_counts, device=device)
    row_global_scale = torch.repeat_interleave(
        result.global_scale,
        token_counts,
    ).unsqueeze(-1)
    effective_scale = result.scale / row_global_scale
    reconstructed = (
        result.q.float().unflatten(-1, (args.hidden // 16, 16))
        * effective_scale.unsqueeze(-1)
    ).flatten(-2).to(x.dtype)
    _record(
        rows,
        "NVFP4 per-expert global amax",
        expected,
        result,
        reconstructed,
        _check_ste(
            lambda value: fake_nvfp4_quantization_ste(
                value,
                tokens_per_expert=[2, 0, 3, 3],
                return_qparams=True,
            ),
            device=device,
        ),
    )

    torch.cuda.synchronize(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print("\n| 方法 | 与默认 QDQ raw mismatch | Q×scale 重构 mismatch | Q dtype | scale shape | STE |")
    print("|---|---:|---:|---|---|---|")
    for name, default_diff, reconstruction_diff, q_dtype, scale_shape, ste in rows:
        print(
            f"| {name} | {default_diff} | {reconstruction_diff} | "
            f"{q_dtype} | `{scale_shape}` | {'通过' if ste else '失败'} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260902)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()

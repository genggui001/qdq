# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare a Torch FP8 E4M3 reference with vLLM's KV-cache quantization.

This script checks both the raw FP8 conversion helper and the actual paged
KV-cache write path. It requires a CUDA build of vLLM with CUDA 11.8 or newer.
"""

import argparse
from dataclasses import dataclass

import torch

from vllm import _custom_ops as ops


FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max


def quantize_bfloat16_to_fp8_e4m3(
    x: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Quantize BF16 values to scaled FP8 E4M3 using only Torch operations.

    This matches vLLM's CUDA conversion:

        fp8 = cvt_fp8_satfinite(float(bf16) / float32_scale)

    Args:
        x: Contiguous CUDA BF16 tensor.
        scale: Positive scalar CUDA tensor with dtype float32.

    Returns:
        A tensor with the same shape as ``x`` and dtype ``float8_e4m3fn``.
    """
    if x.dtype != torch.bfloat16:
        raise TypeError(f"Expected bfloat16 input, got {x.dtype}")
    if not x.is_cuda:
        raise ValueError("The comparison must run on CUDA")
    if scale.dtype != torch.float32 or scale.numel() != 1:
        raise ValueError("scale must be a scalar float32 tensor")
    if scale.item() <= 0:
        raise ValueError("scale must be positive")

    scaled = x.float() / scale
    # vLLM passes __NV_SATFINITE to __nv_cvt_float_to_fp8. An explicit clamp
    # gives Torch the same finite saturation behavior for overflow and infinity.
    scaled = scaled.clamp(min=-FP8_MAX, max=FP8_MAX)
    return scaled.to(FP8_DTYPE)


def absmax_scale(x: torch.Tensor) -> torch.Tensor:
    """Return the per-tensor scale convention used by vLLM: amax / 448."""
    scale = x.float().abs().amax() / FP8_MAX
    return scale.clamp_min(torch.finfo(torch.float32).tiny)


@dataclass
class Comparison:
    name: str
    expected_bytes: torch.Tensor
    actual_bytes: torch.Tensor
    source: torch.Tensor
    scale: torch.Tensor

    def report(self, max_examples: int = 8) -> bool:
        expected = self.expected_bytes.contiguous()
        actual = self.actual_bytes.contiguous()
        mismatch = expected != actual
        mismatch_count = int(mismatch.sum().item())
        total = expected.numel()

        expected_dequant = expected.view(FP8_DTYPE).float() * self.scale
        actual_dequant = actual.view(FP8_DTYPE).float() * self.scale
        source_fp32 = self.source.float()
        quant_error = (actual_dequant - source_fp32).abs()
        implementation_error = (actual_dequant - expected_dequant).abs()

        print(f"\n[{self.name}]")
        print(
            f"  byte match: {total - mismatch_count}/{total} "
            f"({100.0 * (total - mismatch_count) / total:.6f}%)"
        )
        print(f"  max |dequant - BF16 source|: {quant_error.max().item():.8g}")
        print(f"  mean |dequant - BF16 source|: {quant_error.mean().item():.8g}")
        print(
            "  max |vLLM dequant - Torch dequant|: "
            f"{implementation_error.max().item():.8g}"
        )

        if mismatch_count:
            flat_indices = mismatch.flatten().nonzero().flatten()[:max_examples]
            expected_flat = expected.flatten()
            actual_flat = actual.flatten()
            source_flat = source_fp32.flatten()
            print("  first mismatches (flat_index, source, torch_byte, vllm_byte):")
            for index in flat_indices.cpu().tolist():
                print(
                    f"    {index}: {source_flat[index].item():.8g}, "
                    f"0x{expected_flat[index].item():02x}, "
                    f"0x{actual_flat[index].item():02x}"
                )
        return mismatch_count == 0


def compare_direct_conversion(
    x: torch.Tensor,
    scale: torch.Tensor,
) -> Comparison:
    """Compare Torch with vLLM's direct conversion test op."""
    expected = quantize_bfloat16_to_fp8_e4m3(x, scale)
    actual_bytes = torch.empty_like(x, dtype=torch.uint8)
    ops.convert_fp8(
        actual_bytes,
        x,
        scale=scale.item(),
        kv_dtype="fp8_e4m3",
    )
    return Comparison(
        name="vLLM convert_fp8",
        expected_bytes=expected.view(torch.uint8),
        actual_bytes=actual_bytes,
        source=x,
        scale=scale,
    )


def compare_paged_cache_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    block_size: int,
    num_blocks: int,
) -> list[Comparison]:
    """Compare Torch with vLLM's real paged KV-cache write op."""
    num_tokens, num_heads, head_size = key.shape
    num_slots = block_size * num_blocks
    if num_tokens > num_slots:
        raise ValueError("num_tokens must not exceed block_size * num_blocks")

    # Use a nontrivial scatter so the test also checks paged-cache addressing.
    slot_mapping = torch.randperm(num_slots, device=key.device)[:num_tokens]
    slot_mapping = slot_mapping.to(torch.int64)
    cache_shape = (num_blocks, block_size, num_heads, head_size)
    key_cache = torch.empty(cache_shape, dtype=torch.uint8, device=key.device)
    value_cache = torch.empty_like(key_cache)

    ops.reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        "fp8_e4m3",
        k_scale,
        v_scale,
    )

    block_indices = torch.div(slot_mapping, block_size, rounding_mode="floor")
    block_offsets = slot_mapping % block_size
    written_key_bytes = key_cache[block_indices, block_offsets]
    written_value_bytes = value_cache[block_indices, block_offsets]

    expected_key = quantize_bfloat16_to_fp8_e4m3(key, k_scale)
    expected_value = quantize_bfloat16_to_fp8_e4m3(value, v_scale)
    return [
        Comparison(
            name="reshape_and_cache_flash: K",
            expected_bytes=expected_key.view(torch.uint8),
            actual_bytes=written_key_bytes,
            source=key,
            scale=k_scale,
        ),
        Comparison(
            name="reshape_and_cache_flash: V",
            expected_bytes=expected_value.view(torch.uint8),
            actual_bytes=written_value_bytes,
            source=value,
            scale=v_scale,
        ),
    ]


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    capability = torch.cuda.get_device_capability(device)
    print(f"device: {torch.cuda.get_device_name(device)}")
    print(f"compute capability: {capability[0]}.{capability[1]}")
    print(f"torch: {torch.__version__}")
    print(f"FP8 E4M3 finite range: [{-FP8_MAX}, {FP8_MAX}]")

    shape = (args.num_tokens, args.num_heads, args.head_size)
    key = torch.randn(shape, dtype=torch.bfloat16, device=device)
    value = torch.randn(shape, dtype=torch.bfloat16, device=device)

    if args.scale is None:
        k_scale = absmax_scale(key)
        v_scale = absmax_scale(value)
    else:
        k_scale = torch.tensor(args.scale, dtype=torch.float32, device=device)
        v_scale = k_scale.clone()
    print(f"k_scale: {k_scale.item():.9g}")
    print(f"v_scale: {v_scale.item():.9g}")

    comparisons = [compare_direct_conversion(key, k_scale)]
    comparisons.extend(
        compare_paged_cache_write(
            key,
            value,
            k_scale,
            v_scale,
            args.block_size,
            args.num_blocks,
        )
    )
    torch.cuda.synchronize(device)

    results = [comparison.report() for comparison in comparisons]
    all_exact = all(results)
    if not all_exact:
        raise SystemExit("FAILED: Torch and vLLM FP8 bytes differ")
    print("\nPASSED: Torch and vLLM outputs are bitwise identical.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-tokens", type=int, default=37)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--head-size", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Fixed positive scale. By default each tensor uses absmax / 448.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())

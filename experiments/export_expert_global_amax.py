#!/usr/bin/env python3
"""Export expert NVFP4 input global scales as reconstructed global amax values."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open


FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
SCALE_NUMERATOR = FP4_E2M1_MAX * FP8_E4M3_MAX

EXPERT_SCALE_PATTERN = re.compile(
    r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<expert>\d+)\.(?P<projection>gate_proj|up_proj|down_proj)\."
    r"input_global_scale$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read expert input_global_scale tensors from an NVFP4 safetensors "
            "checkpoint and export global_amax = 2688 / input_global_scale."
        )
    )
    parser.add_argument("checkpoint", type=Path, help="Input model.safetensors path")
    parser.add_argument("output", type=Path, help="Output JSON path")
    parser.add_argument(
        "--expected-experts",
        type=int,
        default=256,
        help="Expected experts per discovered layer (default: 256)",
    )
    return parser.parse_args()


def export_global_amax(
    checkpoint: Path,
    output: Path,
    expected_experts: int = 256,
) -> dict:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if expected_experts <= 0:
        raise ValueError("expected_experts must be positive")

    values: dict[str, float] = {}
    coverage: dict[int, dict[int, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    with safe_open(checkpoint, framework="pt", device="cpu") as tensors:
        for name in tensors.keys():
            match = EXPERT_SCALE_PATTERN.match(name)
            if match is None:
                continue

            tensor = tensors.get_tensor(name)
            if tensor.numel() != 1:
                raise ValueError(
                    f"Expected scalar input_global_scale, got {name}: "
                    f"shape={tuple(tensor.shape)}"
                )

            input_global_scale = float(tensor.item())
            if not math.isfinite(input_global_scale) or input_global_scale <= 0:
                raise ValueError(
                    f"Invalid input_global_scale for {name}: {input_global_scale}"
                )

            global_amax = SCALE_NUMERATOR / input_global_scale
            output_name = name.removesuffix(".input_global_scale") + ".global_amax"
            values[output_name] = global_amax

            layer = int(match.group("layer"))
            expert = int(match.group("expert"))
            projection = match.group("projection")
            coverage[layer][expert].add(projection)

    if not values:
        raise ValueError(f"No expert input_global_scale tensors found in {checkpoint}")

    expected_projections = {"gate_proj", "up_proj", "down_proj"}
    coverage_errors = []
    for layer in sorted(coverage):
        experts = coverage[layer]
        expected_ids = set(range(expected_experts))
        actual_ids = set(experts)
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            coverage_errors.append(
                f"layer {layer}: missing experts={missing}, extra experts={extra}"
            )
        for expert in sorted(actual_ids):
            if experts[expert] != expected_projections:
                missing = sorted(expected_projections - experts[expert])
                coverage_errors.append(
                    f"layer {layer}, expert {expert}: missing projections={missing}"
                )

    if coverage_errors:
        raise ValueError("Incomplete expert scale coverage:\n" + "\n".join(coverage_errors))

    layer_ids = sorted(coverage)
    result = {
        "metadata": {
            "source_checkpoint": str(checkpoint.resolve()),
            "formula": "global_amax = (448.0 * 6.0) / input_global_scale",
            "fp8_e4m3_max": FP8_E4M3_MAX,
            "fp4_e2m1_max": FP4_E2M1_MAX,
            "num_layers": len(layer_ids),
            "layer_ids": layer_ids,
            "experts_per_layer": expected_experts,
            "projections": ["gate_proj", "up_proj", "down_proj"],
            "num_values": len(values),
        },
        "global_amax": dict(sorted(values.items())),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary_output.replace(output)
    return result


def main() -> None:
    args = parse_args()
    result = export_global_amax(
        checkpoint=args.checkpoint,
        output=args.output,
        expected_experts=args.expected_experts,
    )
    metadata = result["metadata"]
    print(
        f"Exported {metadata['num_values']} global_amax values from "
        f"{metadata['num_layers']} layers to {args.output}"
    )


if __name__ == "__main__":
    main()

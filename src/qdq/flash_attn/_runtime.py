"""Checks are scoped to explicit attention use, never ordinary qdq imports."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
NATIVE = ("_fp8_qdq_sm80", "_fp8_qdq_sm80_d256", "_fp8_qdq_sm80_dkv", "_fp8_qdq_sm80_dkv_batch")
INSTALL_HINT = (
    "Install the matching A100 qdq wheel, or build from source with "
    "QDQ_BUILD_FLASH_ATTN=1 and QDQ_FLASH_ATTN_PTXAS=/path/to/ptxas-13.3.33; "
    "see docs/flash_attn.md. Other qdq quantizers do not need this backend."
)


def check_environment() -> None:
    import torch
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("qdq.flash_attn requires Linux and Python 3.12. " + INSTALL_HINT)
    try:
        import triton
    except ImportError as exc:
        raise ImportError("qdq.flash_attn requires Triton 3.5.1. " + INSTALL_HINT) from exc
    if torch.__version__ != "2.9.1+cu128" or triton.__version__ != "3.5.1":
        raise RuntimeError(
            "qdq.flash_attn requires torch 2.9.1+cu128 and triton 3.5.1; "
            f"found torch {torch.__version__}, triton {triton.__version__}. " + INSTALL_HINT
        )
    if os.environ.get("FLASH_ATTN_FP8_QDQ_BACKEND", "auto") != "auto":
        raise RuntimeError("Recommended attention requires FLASH_ATTN_FP8_QDQ_BACKEND=auto (or unset)")
    for stem in NATIVE:
        try:
            importlib.import_module(f"{__package__}.{stem}")
        except ImportError as exc:
            raise ImportError(f"Required attention extension {stem} could not load. " + INSTALL_HINT) from exc
    tool = Path(os.environ.get("FLASH_ATTN_FP8_QDQ_MMA_PTXAS") or ROOT / "_tools/ptxas").expanduser()
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise RuntimeError(f"Required PTXAS is missing or not executable: {tool}. " + INSTALL_HINT)


def runtime_info(*, verify_hashes: bool = False, check_cuda: bool = False) -> dict:
    """Inspect this attention build; GPU discovery is explicitly opt-in."""
    check_environment()
    import torch
    import triton
    manifest = json.loads((ROOT / "release_manifest.json").read_text())
    build_path = ROOT / "build_manifest.json"
    if not build_path.is_file():
        raise RuntimeError("Attention build manifest is missing. " + INSTALL_HINT)
    build = json.loads(build_path.read_text())
    tool = Path(os.environ.get("FLASH_ATTN_FP8_QDQ_MMA_PTXAS") or ROOT / "_tools/ptxas").expanduser().resolve()
    modules = {stem: importlib.import_module(f"{__package__}.{stem}").__file__ for stem in NATIVE}
    result = dict(version=manifest["version"], attention_version=manifest["attention_version"],
                  baseline_commit=manifest["baseline_commit"], package_dir=str(ROOT),
                  build_mode=build["build_mode"], torch=torch.__version__, triton=triton.__version__,
                  ptxas=str(tool), mode="fa3", backend="auto", native_modules=modules,
                  cache=os.environ.get("FLASH_ATTN_FP8_QDQ_MMA_CACHE_DIR") or str(
                      Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "qdq/flash_attn/mma_v1"))
    if verify_hashes:
        def verify(path, expected):
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Attention release file hash mismatch: {path}")
        for name, expected in manifest["package_sha256"].items():
            verify(ROOT / name, expected)
        for stem, expected in build["native_sha256"].items():
            verify(modules[stem], expected)
        verify(tool, manifest["ptxas_sha256"])
        result["hashes_verified"] = True
    if check_cuda:
        device = torch.cuda.current_device()
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise RuntimeError("qdq.flash_attn is qualified for A100 (SM80)")
        result["gpu"] = dict(device=device, name=torch.cuda.get_device_name(device), capability=[8, 0])
    return result

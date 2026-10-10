"""Optional SM80 build; the default qdq build does not import torch/CUDA."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys

from setuptools import setup

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "src/qdq/flash_attn"
extensions, commands, options = [], {}, {}
if os.environ.get("QDQ_BUILD_FLASH_ATTN") == "1":
    import torch
    import triton
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    compat = runpy.run_path(str(PKG / "_compat.py"))
    compat["check_runtime"](sys.platform, sys.version_info, torch.__version__, triton.__version__)
    # Python tags alone cannot distinguish the two CPython 3.12 Torch ABIs.
    torch_tag = torch.__version__.split("+")[0].replace(".", "")
    cuda_tag = torch.version.cuda.replace(".", "")
    options["bdist_wheel"] = {"build_number": f"1torch{torch_tag}cu{cuda_tag}"}
    manifest = json.loads((PKG / "release_manifest.json").read_text())
    for relative, expected in manifest["vendored_source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen attention source changed: {relative}")
    tool = Path(os.environ.get("QDQ_FLASH_ATTN_PTXAS") or PKG / "_tools/ptxas").expanduser().resolve()
    if not tool.is_file() or hashlib.sha256(tool.read_bytes()).hexdigest() != manifest["ptxas_sha256"]:
        raise RuntimeError("Set QDQ_FLASH_ATTN_PTXAS to the qualified NVIDIA Linux x86_64 PTXAS 13.3.33 (see docs/flash_attn.md)")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ.setdefault("MAX_JOBS", "2")
    target = Path(CUDA_HOME) / "targets/x86_64-linux" if CUDA_HOME else None
    inc = [str(target / "include")] if target and (target / "include").is_dir() else []
    lib = [str(target / "lib")] if target and (target / "lib").is_dir() else []
    forward_flags = ["-O3", "-std=c++17", "--expt-relaxed-constexpr", "--expt-extended-lambda",
                     "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
                     "--threads", "2", "-lineinfo"]
    backward_flags = ["-O3", "-std=c++17", "--expt-relaxed-constexpr", "--fmad=false", "-lineinfo", "-Xptxas=-v"]
    native_root = ROOT / "csrc/flash_attn_fp8_qdq"
    for stem, directory, files, forward in [
        ("_fp8_qdq_sm80", "fp8_qdq", ["qdq_fwd.cu"], True),
        ("_fp8_qdq_sm80_d256", "fp8_qdq_d256", ["qdq_fwd.cu"], True),
        ("_fp8_qdq_sm80_dkv", "fp8_qdq_dkv", ["qdq_dkv.cpp", "qdq_dkv_kernel.cu"], False),
        ("_fp8_qdq_sm80_dkv_batch", "fp8_qdq_dkv_batch", ["qdq_dkv_batch.cpp", "qdq_dkv_batch_kernel.cu"], False),
    ]:
        extensions.append(CUDAExtension(
            "qdq.flash_attn." + stem,
            [f"csrc/flash_attn_fp8_qdq/{directory}/{f}" for f in files],
            include_dirs=[str(native_root / directory), str(ROOT / "third_party/flash_attn/src"),
                          str(ROOT / "third_party/cutlass/include"), *inc], library_dirs=lib,
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": forward_flags if forward else backward_flags}))

    class AttentionBuild(BuildExtension):
        def run(self):
            super().run()
            # Editable builds also need the tool/manifest beside the source Python files.
            dest = PKG if self.inplace or getattr(self, "editable_mode", False) else Path(self.build_lib) / "qdq/flash_attn"
            dest.mkdir(parents=True, exist_ok=True)
            tools = dest / "_tools"
            tools.mkdir(exist_ok=True)
            target_tool = tools / "ptxas"
            if tool != target_tool.resolve():
                shutil.copy2(tool, target_tool)
            target_tool.chmod(0o755)
            native_hashes = {}
            for ext in self.extensions:
                path = Path(self.get_ext_fullpath(ext.name))
                native_hashes[ext.name.rsplit(".", 1)[1]] = hashlib.sha256(path.read_bytes()).hexdigest()
            build = dict(build_mode="source", build_torch=torch.__version__,
                         build_python=list(sys.version_info[:2]), build_triton=triton.__version__,
                         build_cuda=torch.version.cuda,
                         cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, native_sha256=native_hashes,
                         nvcc_forward_flags=forward_flags, nvcc_backward_flags=backward_flags, sm=80)
            (dest / "build_manifest.json").write_text(json.dumps(build, indent=2) + "\n")

    commands["build_ext"] = AttentionBuild

setup(ext_modules=extensions, cmdclass=commands, options=options, zip_safe=False)

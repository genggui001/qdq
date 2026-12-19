"""Optional SM80/SM90 attention build. Ordinary qdq builds do not import torch."""
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

from setuptools import setup

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "src/qdq/flash_attn"
extensions, commands, options = [], {}, {}
if os.environ.get("QDQ_BUILD_FLASH_ATTN") == "1":
    import torch
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

    compat = runpy.run_path(str(PKG / "_compat.py"))
    compat["check_runtime"](sys.platform, sys.version_info, torch.__version__)
    # Python tags alone cannot distinguish the two CPython 3.12 Torch ABIs.
    torch_tag = torch.__version__.split("+")[0].replace(".", "")
    cuda_tag = torch.version.cuda.replace(".", "")
    targets = compat["SUPPORTED_CAPABILITIES"]
    arch_tag = "".join(f"sm{major}{minor}" for major, minor in targets)
    options["bdist_wheel"] = {"build_number": f"2torch{torch_tag}cu{cuda_tag}{arch_tag}"}
    manifest = json.loads((PKG / "release_manifest.json").read_text())
    for relative, expected in manifest["vendored_source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen attention source changed: {relative}")
    # Always produce both cubins, even on a single-architecture or CPU-only host.
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(f"{major}.{minor}" for major, minor in targets)
    os.environ.setdefault("MAX_JOBS", "2")
    target = Path(CUDA_HOME) / "targets/x86_64-linux" if CUDA_HOME else None
    inc = [str(target / "include")] if target and (target / "include").is_dir() else []
    lib = [str(target / "lib")] if target and (target / "lib").is_dir() else []
    config = runpy.run_path(str(PKG / "_build_config.py"))
    native_root = ROOT / "csrc/flash_attn_fp8_qdq"
    for stem, directory, files, flags in config["EXTENSIONS"]:
        extensions.append(CUDAExtension(
            "qdq.flash_attn." + stem,
            [f"csrc/flash_attn_fp8_qdq/{directory}/{f}" for f in files],
            include_dirs=[str(native_root / directory), str(ROOT / "third_party/flash_attn/src"),
                          str(ROOT / "third_party/cutlass/include"), *inc], library_dirs=lib,
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": flags}))

    class AttentionBuild(BuildExtension):
        def build_extension(self, ext):
            # Several heads compile the same .cu with different macros. Keep their
            # object files and Ninja state separate, including for build_ext -j.
            command = copy(self)
            command.build_temp = str(Path(self.build_temp) / arch_tag / ext.name)
            super(AttentionBuild, command).build_extension(ext)

        def run(self):
            # setuptools' timestamp check alone misses changes in GPU targets.
            self.force = True
            super().run()
            # Editable builds also need the build manifest beside the Python files.
            dest = PKG if self.inplace or getattr(self, "editable_mode", False) else Path(self.build_lib) / "qdq/flash_attn"
            dest.mkdir(parents=True, exist_ok=True)
            native_hashes = {}
            for ext in self.extensions:
                path = Path(self.get_ext_fullpath(ext.name))
                native_hashes[ext.name.rsplit(".", 1)[1]] = hashlib.sha256(path.read_bytes()).hexdigest()
            build = dict(build_mode="source", build_torch=torch.__version__,
                         build_python=list(sys.version_info[:2]), backend="cuda-cpp-aot",
                         build_cuda=torch.version.cuda,
                         cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, native_sha256=native_hashes,
                         nvcc_flags={entry[0]: entry[3] for entry in config["EXTENSIONS"]},
                         recommended_revision=267, sm=compat["SUPPORTED_SMS"])
            (dest / "build_manifest.json").write_text(json.dumps(build, indent=2) + "\n")

    commands["build_ext"] = AttentionBuild

setup(ext_modules=extensions, cmdclass=commands, options=options, zip_safe=False)

"""Frozen recommended267 AOT configurations; no Torch or CUDA import here.

Keep the original template macro names so device code can be audited against
the qualified kernels. All dimension variants are built when creating a wheel.
"""

FORWARD_FLAGS = [
    "-O3", "-std=c++17", "--expt-relaxed-constexpr", "--expt-extended-lambda",
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
    "--threads", "2", "-lineinfo",
]
GENERIC_FLAGS = ["-O3", "-std=c++17", "--expt-relaxed-constexpr", "--fmad=false", "-lineinfo", "-Xptxas=-v"]
FUSED_FLAGS = ["-O3", "-std=c++17", "--use_fast_math", "--expt-relaxed-constexpr",
               "--expt-extended-lambda", "-lineinfo", "-Xptxas=-v"]

# (extension, source directory, translation units, nvcc flags)
EXTENSIONS = [
    ("_fp8_qdq_cuda", "fp8_qdq_cuda", ["bindings.cpp", "aux.cu", "dq.cu", "dkv.cu", "fwd.cu"], GENERIC_FLAGS),
    ("_fp8_qdq_sm80", "fp8_qdq", ["qdq_fwd.cu"], FORWARD_FLAGS + ["-Xptxas=-v", "-DSOFTMAX267=2", "-DINTRIN267=1", "-DBIAS267=1"]),
    ("_fp8_qdq_sm80_d256", "fp8_qdq_d256", ["qdq_fwd.cu"], FORWARD_FLAGS),
    ("_fp8_qdq_sm80_d192", "fp8_qdq_d192", ["qdq_fwd.cu"], FORWARD_FLAGS),
    ("_fp8_qdq_sm80_dkv", "fp8_qdq_dkv", ["qdq_dkv.cpp", "qdq_dkv_kernel.cu"], GENERIC_FLAGS),
    ("_fp8_qdq_sm80_dkv_batch", "fp8_qdq_dkv_batch", ["qdq_dkv_batch.cpp", "qdq_dkv_batch_kernel.cu"], GENERIC_FLAGS),
]

FORWARD_CONFIG = {32: (64, 4, 160, 1), 64: (128, 8, 160, 0),
                  96: (128, 8, 128, 0), 160: (64, 4, 160, 0), 224: (64, 4, 128, 0)}
for d, (bm, nw, ln, matched) in FORWARD_CONFIG.items():
    macros = dict(HD264=d, BM264=bm, NW264=nw, LN264=ln,
                  MATCH_SUM264=matched, QREG264=0, SHARE264=0)
    EXTENSIONS.append((f"_fp8_qdq_fwd_d{d}", "fp8_qdq_fwd", ["qdq_fwd.cu"],
                       FUSED_FLAGS + ["-DFLASH_NAMESPACE=fa264"] + [f"-D{k}={v}" for k, v in macros.items()]))

# BM, BN, MMA warps for S/dP, dKV and dQ, V in registers, no double buffer, logical K.
BACKWARD_CONFIG = {
    "d32": (32, (64, 64, 2, 2, 2, 1, 0, 160), "small", 4),
    "d64": (64, (64, 64, 2, 2, 2, 1, 0, 160), "small", 4),
    "d96": (96, (64, 128, 2, 4, 4, 0, 0, 128), "small", 8),
    "d128_middle": (128, (64, 64, 2, 2, 2, 0, 1, 224), "small", 4),
    "d128": (128, (64, 128, 2, 4, 2, 0, 1, 224), "base", 8),
    "d160": (160, (64, 64, 4, 4, 4, 0, 0, 160), "base", 8),
    "d192": (192, (64, 64, 4, 2, 2, 0, 0, 160), "base", 8),
    "d224": (224, (64, 64, 4, 4, 4, 0, 1, 128), "base", 8),
}
for suffix, (d, config, family, nw) in BACKWARD_CONFIG.items():
    namespace = "fa267" if suffix == "d128_middle" else "fa265" if family == "small" else "fa262"
    flags = FUSED_FLAGS + ["-DFA259_STAGE=5", f"-DFLASH_NAMESPACE={namespace}", f"-DHD262={d}"]
    flags += [f"-D{k}={v}" for k, v in zip(
        ["BM262", "BN262", "MS262", "NKV262", "MQ262", "VREG262", "NODB262", "LN262"], config)]
    if nw == 4:
        flags += ["-DNW265=4", "-DFUSEDS265=1", "-DBIAS265=1", "-DWARPHIST265=1"]
    directory = "fp8_qdq_bwd_small" if family == "small" else "fp8_qdq_bwd"
    EXTENSIONS.append((f"_fp8_qdq_bwd_{suffix}", directory, ["multidim_v2.cu"], flags))
EXTENSIONS.append(("_fp8_qdq_bwd_d256", "fp8_qdq_bwd_d256", ["residual.cu"],
                   FUSED_FLAGS + ["-DFA259_STAGE=5", "-DFLASH_NAMESPACE=fa261"]))
NATIVE = tuple(entry[0] for entry in EXTENSIONS)

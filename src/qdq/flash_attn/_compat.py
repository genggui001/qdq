"""Qualified source-build environments; keep this module dependency-free."""

SUPPORTED_RUNTIMES = (
    ((3, 12), "2.9.1+cu128", "3.5.1"),
    ((3, 10), "2.13.0+cu129", "3.7.1"),
    ((3, 12), "2.13.0+cu132", "3.7.1"),
)
SUPPORTED_TRITON = frozenset(row[2] for row in SUPPORTED_RUNTIMES)


def check_runtime(platform, python_version, torch_version, triton_version):
    actual = (tuple(python_version[:2]), str(torch_version), str(triton_version))
    if platform != "linux" or actual not in SUPPORTED_RUNTIMES:
        supported = "; ".join(
            f"Python {py[0]}.{py[1]} / torch {pt} / triton {tt}"
            for py, pt, tt in SUPPORTED_RUNTIMES
        )
        raise RuntimeError(
            f"qdq.flash_attn requires a qualified Linux runtime: {supported}. "
            f"Found {platform}, Python {actual[0]}, torch {torch_version}, triton {triton_version}."
        )


def check_build(build, *, python_version, torch_version, triton_version, cxx11_abi):
    """Reject another environment's native wheel before loading its extensions."""
    expected = dict(build_python=list(python_version[:2]), build_torch=str(torch_version),
                    build_triton=str(triton_version), cxx11_abi=bool(cxx11_abi))
    mismatches = [f"{key}: wheel={build.get(key)!r}, runtime={value!r}"
                  for key, value in expected.items() if build.get(key) != value]
    if mismatches:
        raise RuntimeError("Attention wheel/runtime mismatch; rebuild with this environment's Python. "
                           + "; ".join(mismatches))

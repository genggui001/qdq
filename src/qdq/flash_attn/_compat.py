"""Qualified source-build environments; keep this module dependency-free."""

SUPPORTED_CAPABILITIES = ((8, 0), (9, 0))
SUPPORTED_SMS = [10 * major + minor for major, minor in SUPPORTED_CAPABILITIES]

SUPPORTED_RUNTIMES = (
    ((3, 12), "2.9.1+cu128"),
    ((3, 10), "2.13.0+cu129"),
    ((3, 12), "2.13.0+cu132"),
)


def check_capability(capability):
    if capability not in SUPPORTED_CAPABILITIES:
        major, minor = capability
        raise RuntimeError(f"qdq.flash_attn requires SM80 or SM90, got SM{major}{minor}")


def check_runtime(platform, python_version, torch_version):
    actual = (tuple(python_version[:2]), str(torch_version))
    if platform != "linux" or actual not in SUPPORTED_RUNTIMES:
        supported = "; ".join(
            f"Python {py[0]}.{py[1]} / torch {pt}" for py, pt in SUPPORTED_RUNTIMES
        )
        raise RuntimeError(
            f"qdq.flash_attn requires a qualified Linux runtime: {supported}. "
            f"Found {platform}, Python {actual[0]}, torch {torch_version}."
        )


def check_build(build, *, python_version, torch_version, cxx11_abi):
    """Reject another environment's native wheel before loading its extensions."""
    expected = dict(build_python=list(python_version[:2]), build_torch=str(torch_version),
                    cxx11_abi=bool(cxx11_abi), sm=SUPPORTED_SMS)
    mismatches = [f"{key}: wheel={build.get(key)!r}, runtime={value!r}"
                  for key, value in expected.items() if build.get(key) != value]
    if mismatches:
        raise RuntimeError("Attention wheel/runtime mismatch; rebuild with this environment's Python. "
                           + "; ".join(mismatches))

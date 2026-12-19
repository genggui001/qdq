"""The optional composite operator must not change ordinary qdq imports."""
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import qdq
from qdq import flash_attn


def test_flash_attn_public_api():
    assert flash_attn.__all__ == ["flash_attn_func_fp8_qdq", "flash_attn_varlen_func_fp8_qdq"]
    for name in flash_attn.__all__:
        fn = getattr(flash_attn, name)
        assert getattr(qdq, name) is fn
        sig = inspect.signature(fn)
        for name in ("query_scale", "key_scale", "value_scale"):
            assert sig.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert sig.parameters[name].default is inspect.Parameter.empty
        assert sig.parameters["qdq_mode"].default == "fa3"


def test_import_does_not_load_attention_backend_or_cuda():
    code = '''
import importlib.abc
import sys
import torch
class BlockAttention(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("qdq.flash_attn._cuda", "qdq.flash_attn._triton", "qdq.flash_attn._compiler", "qdq.flash_attn._fp8_qdq", "flash_attn_fp8_qdq", "flash_attn.")):
            raise ImportError("attention backend deliberately unavailable")
sys.meta_path.insert(0, BlockAttention())
import qdq
from qdq.flash_attn import flash_attn_func_fp8_qdq
assert qdq.flash_attn_func_fp8_qdq is flash_attn_func_fp8_qdq
assert not torch.cuda.is_initialized()
x = torch.randn(2, 32, requires_grad=True)
qdq.fake_int4_quantization_ste(x, group_size=32).sum().backward()
assert torch.equal(x.grad, torch.ones_like(x))
'''
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                            PYTHONPATH=str(Path(qdq.__file__).resolve().parent.parent) + os.pathsep + os.environ.get("PYTHONPATH", "")))


def test_missing_extension_reports_installation_hint(monkeypatch, tmp_path):
    from qdq.flash_attn import _runtime
    # Exercise the backend error without relying on any CUDA device or toolkit.
    monkeypatch.setattr(_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_runtime.sys, "version_info", (3, 12))
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu128")
    import types
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="3.5.1"))
    monkeypatch.setattr(_runtime, "ROOT", tmp_path)
    (tmp_path / "build_manifest.json").write_text(json.dumps(dict(
        build_python=[3, 12], build_torch="2.9.1+cu128", build_triton="3.5.1",
        cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, sm=[80, 90])))
    def missing(name):
        raise ImportError("missing native extension")
    monkeypatch.setattr(_runtime.importlib, "import_module", missing)
    monkeypatch.delenv("FLASH_ATTN_FP8_QDQ_BACKEND", raising=False)
    with pytest.raises(ImportError, match="Required attention extension.*QDQ_BUILD_FLASH_ATTN=1"):
        _runtime.check_environment()


@pytest.mark.parametrize("field,wrong", [
    ("build_python", [3, 9]), ("build_torch", "another-torch-wheel"),
    ("cxx11_abi", None), ("sm", 80), ("sm", [90]),
])
def test_wrong_wheel_rejected_before_native_load(monkeypatch, tmp_path, field, wrong):
    from qdq.flash_attn import _runtime
    import types
    monkeypatch.setattr(_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_runtime.sys, "version_info", (3, 12))
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu128")
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="3.5.1"))
    monkeypatch.setattr(_runtime, "ROOT", tmp_path)
    monkeypatch.delenv("FLASH_ATTN_FP8_QDQ_BACKEND", raising=False)
    build = dict(build_python=[3, 12], build_torch="2.9.1+cu128", build_triton="3.5.1",
                 cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI, sm=[80, 90])
    build[field] = wrong
    (tmp_path / "build_manifest.json").write_text(json.dumps(build))
    def unexpected_load(name):
        pytest.fail("Mismatched wheel attempted a native extension import: " + name)
    monkeypatch.setattr(_runtime.importlib, "import_module", unexpected_load)
    with pytest.raises(RuntimeError, match="wheel/runtime mismatch.*" + field):
        _runtime.check_environment()


def test_cpu_input_rejected_before_backend_load():
    x = torch.ones(1, 2, 1, 64, dtype=torch.bfloat16)
    s = torch.ones((), dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA BF16"):
        flash_attn.flash_attn_func_fp8_qdq(x, x, x, query_scale=s, key_scale=s, value_scale=s)


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (8, 9), (9, 1)])
def test_device_check_and_diagnostics_agree(monkeypatch, capability):
    from qdq.flash_attn import _core, _runtime

    # Exercise both device checks without loading native code or initializing CUDA.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test device")
    monkeypatch.setattr(_runtime, "check_environment", lambda: {"build_mode": "source"})
    monkeypatch.setattr(_runtime, "NATIVE", ())
    device = torch.device("cuda:0")
    if capability in ((8, 0), (9, 0)):
        _core._check_device.__wrapped__(device)
        assert _runtime.runtime_info(check_cuda=True)["gpu"]["capability"] == list(capability)
    else:
        with pytest.raises(RuntimeError, match="SM80 or SM90"):
            _core._check_device.__wrapped__(device)
        with pytest.raises(RuntimeError, match="SM80 or SM90"):
            _runtime.runtime_info(check_cuda=True)

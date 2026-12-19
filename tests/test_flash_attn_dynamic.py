"""Changing packing metadata must never enter a runtime compiler."""
import os
import random
import subprocess

import pytest
import torch
import qdq.flash_attn as fa

pytestmark = pytest.mark.skipif(os.environ.get("QDQ_TEST_FLASH_ATTN") != "1", reason="opt-in SM80/SM90 tests")


def test_unseen_lengths_without_jit(monkeypatch, tmp_path):
    # Initialize libraries before prohibiting compiler processes. The first
    # attention call itself is still inside the protected region.
    torch.cuda.init()
    import triton
    import triton.compiler
    import triton.runtime.jit
    import torch.utils.cpp_extension as cpp

    def forbidden(*args, **kwargs):
        pytest.fail("Attention attempted runtime compilation")

    monkeypatch.setattr(triton, "compile", forbidden)
    monkeypatch.setattr(triton.compiler, "compile", forbidden)
    monkeypatch.setattr(triton.runtime.jit.JITFunction, "run", forbidden)
    monkeypatch.setattr(cpp, "load", forbidden)
    monkeypatch.setattr(cpp, "load_inline", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("FLASH_ATTN_FP8_QDQ_MMA_CACHE_DIR", str(tmp_path / "mma"))
    rng = random.Random(213509)
    torch.manual_seed(213509)
    scale = torch.tensor(0.02, device="cuda")
    opts = dict(query_scale=scale, key_scale=scale, value_scale=scale)
    cases = []
    for i in range(96):
        batch = rng.randint(1, 4)
        ql = [rng.randint(0, 273) for _ in range(batch)]
        kl = [rng.randint(0, 289) for _ in range(batch)]
        cases.append((ql, kl, (7, 16, 32, 64, 96, 128, 192, 256)[i % 8]))
    # Exercise both sides of long-length boundaries without quadratic work.
    for n in (1023, 1024, 4095, 4096, 32767, 32768, 32769, 65535, 65536, 65537):
        cases.extend([([17], [n], 128), ([n], [17], 256)])
    seen = set()
    for i, (ql, kl, d) in enumerate(cases):
        seen.add((sum(ql), sum(kl), max(ql), max(kl), len(ql)))
        xs = [torch.randn(n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
              for n, h in ((sum(ql), 4), (sum(kl), 2), (sum(kl), 2))]
        cq = torch.tensor([0, *torch.tensor(ql).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
        ck = torch.tensor([0, *torch.tensor(kl).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
        settings = dict(causal=bool(i % 2))
        if i < 96 and i % 11 == 0:
            settings.update(window_size=(17, 3), softcap=2.0,
                            alibi_slopes=torch.rand(len(ql), 4, device="cuda"))
        if i < 96 and i % 13 == 0:
            settings["dropout_p"] = 0.1
        y = fa.flash_attn_varlen_func_fp8_qdq(*xs, cq, ck, max(ql), max(kl), **opts, **settings)
        grad = torch.autograd.grad(y, xs, torch.ones_like(y))
        for field, actual in zip(("out", "dq", "dk", "dv"), (y, *grad)):
            assert torch.isfinite(actual).all().item(), (i, ql, kl, d, field, settings)
        if len(ql) == 1:
            dense = fa.flash_attn_func_fp8_qdq(*[x.unsqueeze(0) for x in xs], **opts, **settings)
            dg = torch.autograd.grad(dense, xs, torch.ones_like(dense))
            for actual in (dense, *dg):
                assert torch.isfinite(actual).all().item(), (i, ql, kl, d, "dense", settings)
    assert len(seen) == len(cases)
    assert not list(tmp_path.rglob("*")), "Attention wrote a runtime compiler cache"


@pytest.mark.parametrize("d", [7, 96, 128, 256])
def test_empty_and_overstated_maximum(d):
    scale = torch.tensor(.02, device="cuda")
    xs = [torch.randn(n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
          for n, h in ((17, 4), (31, 2), (31, 2))]
    cq = torch.tensor([0, 0, 17, 17], device="cuda", dtype=torch.int32)
    ck = torch.tensor([0, 13, 13, 31], device="cuda", dtype=torch.int32)
    y = fa.flash_attn_varlen_func_fp8_qdq(*xs, cq, ck, 1025, 2049,
          query_scale=scale, key_scale=scale, value_scale=scale, causal=True)
    for result in (y, *torch.autograd.grad(y, xs, torch.ones_like(y))):
        assert torch.count_nonzero(result).item() == 0


@pytest.mark.parametrize("n", [31, 33, 159, 161, 271, 1041])
def test_d192_logical_tail_uses_bounded_mma_storage(n):
    # LN160 ends in 32 logical rows. An eight-warp producer spans 64 physical
    # rows and must not write beyond a 32-row allocation or into the next tile.
    torch.manual_seed(213700+n)
    scale=torch.tensor(.02,device="cuda")
    xs=[torch.randn(1,t,h,192,device="cuda",dtype=torch.bfloat16,requires_grad=True)
        for t,h in ((193,4),(n,2),(n,2))]
    y=fa.flash_attn_func_fp8_qdq(*xs,query_scale=scale,key_scale=scale,value_scale=scale,causal=True)
    dy=torch.randn_like(y)
    expected=torch.autograd.grad(y,xs,dy)
    cq=torch.tensor([0,193],device="cuda",dtype=torch.int32)
    ck=torch.tensor([0,n],device="cuda",dtype=torch.int32)
    packed=fa.flash_attn_varlen_func_fp8_qdq(*[x[0] for x in xs],cq,ck,193,n,
        query_scale=scale,key_scale=scale,value_scale=scale,causal=True)
    actual=torch.autograd.grad(packed,xs,dy[0])
    for a,b in zip((y[0],*expected),(packed,*actual)):
        assert torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
        assert (a.double()-b.double()).norm() <= 5e-4*b.double().norm()+1e-7


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("maxq", [64*65535+1, 64*65535*2+7])
def test_d256_large_maxq_without_native_grid_overflow(causal, maxq, monkeypatch, tmp_path):
    # Enough real work to activate native D256; maxq is only a runtime hint.
    torch.manual_seed(2811511)
    xs=[torch.randn(n,h,256,device="cuda",dtype=torch.bfloat16,requires_grad=True)
        for n,h in [(1024,16),(1025,4),(1025,4)]]
    scales=[x.detach().abs().amax().float()/448 for x in xs]
    opts=dict(zip(["query_scale","key_scale","value_scale"],scales),causal=causal)
    cq=torch.tensor([0,1024],device="cuda",dtype=torch.int32)
    ck=torch.tensor([0,1025],device="cuda",dtype=torch.int32)
    dy=torch.randn_like(xs[0])
    def run(hint):
        y=fa.flash_attn_varlen_func_fp8_qdq(*xs,cq,ck,hint,1025,**opts)
        return y,*torch.autograd.grad(y,xs,dy)
    expected=run(1024)
    backend=fa._core._load_backend()
    def forbidden_native(*args,**kwargs):
        pytest.fail("D256 native launch would exceed CUDA grid.y")
    monkeypatch.setattr(backend._native_d256,"forward",forbidden_native)
    import triton
    import triton.compiler
    import triton.runtime.jit
    import torch.utils.cpp_extension as cpp
    def forbidden_compile(*args,**kwargs):
        pytest.fail("Changing maxq attempted runtime compilation")
    monkeypatch.setattr(triton,"compile",forbidden_compile)
    monkeypatch.setattr(triton.compiler,"compile",forbidden_compile)
    monkeypatch.setattr(triton.runtime.jit.JITFunction,"run",forbidden_compile)
    monkeypatch.setattr(cpp,"load",forbidden_compile)
    monkeypatch.setattr(cpp,"load_inline",forbidden_compile)
    monkeypatch.setattr(subprocess,"Popen",forbidden_compile)
    monkeypatch.setenv("TRITON_CACHE_DIR",str(tmp_path/"triton"))
    monkeypatch.setenv("FLASH_ATTN_FP8_QDQ_MMA_CACHE_DIR",str(tmp_path/"mma"))
    for actual,reference in zip(run(maxq),expected):
        assert torch.isfinite(actual).all()
        relative=(actual.double()-reference.double()).norm()/reference.double().norm()
        assert relative<0.01,relative.item()
    assert not list(tmp_path.rglob("*"))

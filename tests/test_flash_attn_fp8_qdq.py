"""Installation, independent STE, layout and CUDA Graph release checks."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

import qdq
import qdq.flash_attn as fa
from qdq.flash_attn._runtime import runtime_info

pytestmark = pytest.mark.skipif(
    os.environ.get("QDQ_TEST_FLASH_ATTN") != "1",
    reason="opt-in SM80/SM90 backend tests: set QDQ_TEST_FLASH_ATTN=1",
)


def scales(xs):
    return dict(zip(("query_scale", "key_scale", "value_scale"),
                    [(x.detach().abs().amax().float() / 448).clamp_min(torch.finfo(torch.float32).tiny) for x in xs]))


def test_import_without_gpu_or_flash_attn():
    code = "import sys, torch; import qdq.flash_attn; assert 'flash_attn' not in sys.modules; assert not torch.cuda.is_initialized()"
    subprocess.run([sys.executable, "-c", code], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="",
                            PYTHONPATH=str(Path(qdq.__file__).resolve().parent.parent) + os.pathsep + os.environ.get("PYTHONPATH", "")))


def test_installed_manifest():
    info = runtime_info(verify_hashes=True, check_cuda=True)
    assert info["hashes_verified"]
    assert info["build"]["sm"] == [80, 90]
    assert info["gpu"]["capability"] == list(torch.cuda.get_device_capability())
    # Build hosts can inspect both architectures even when only one GPU is visible.
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump:
        for path in info["native_modules"].values():
            elfs = subprocess.check_output([cuobjdump, "--list-elf", path], text=True)
            assert ".sm_80.cubin" in elfs and ".sm_90.cubin" in elfs, (path, elfs)


def test_reject_experimental_mode():
    x = torch.empty(1, 0, 1, 64, device="cuda", dtype=torch.bfloat16)
    s = torch.ones((), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="fa3"):
        fa.flash_attn_func_fp8_qdq(x, x, x, query_scale=s, key_scale=s, value_scale=s, qdq_mode="fast")


def test_independent_single_tile_ste():
    torch.manual_seed(209101)
    xs = [torch.randn(1, n, h, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
          for n, h in [(37, 4), (71, 2), (71, 2)]]
    opts = scales(xs)
    y = fa.flash_attn_func_fp8_qdq(*xs, **opts)
    dy = torch.randn_like(y)
    actual = torch.autograd.grad(y, xs, dy)
    # Entire K fits one FA3 logical tile. Quantization uses Torch's FP8
    # conversion; FP64 matmuls/reductions independently express identity STE.
    ref_xs = [x.detach().double().requires_grad_() for x in xs]
    codes = []
    for x, s in zip(ref_xs, opts.values()):
        z = x / s.double()
        rounded = z.clamp(-448, 448).float().to(torch.float8_e4m3fn).double()
        codes.append((z + (rounded - z).detach()).transpose(1, 2))
    q, k, v = codes
    k, v = [x.repeat_interleave(2, dim=1) for x in (k, v)]
    score = (q @ k.transpose(-1, -2)) * opts["query_scale"].double() * opts["key_scale"].double() / 8
    prob = (score - score.amax(-1, keepdim=True).detach()).exp() * 256
    rounded = prob.float().to(torch.float8_e4m3fn).double()
    pq = prob + (rounded - prob).detach()
    ref = ((pq @ v) / prob.sum(-1, keepdim=True) * opts["value_scale"].double()).transpose(1, 2)
    expected = torch.autograd.grad(ref, ref_xs, dy.double())
    for a, b in zip([y, *actual], [ref, *expected]):
        err = (a.double() - b).norm() / b.norm()
        assert err < 0.01, err.item()


@pytest.mark.parametrize("d", [64, 128, 256])
def test_dense_varlen_and_auxiliary(d):
    torch.manual_seed(209200 + d)
    xs = [torch.randn(1, n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
          for n, h in [(193, 8), (271, 2), (271, 2)]]
    opts = dict(scales(xs), causal=True, return_attn_probs=True)
    dense = fa.flash_attn_func_fp8_qdq(*xs, **opts)
    cq = torch.tensor([0, 0, 193], device="cuda", dtype=torch.int32)
    ck = torch.tensor([0, 0, 271], device="cuda", dtype=torch.int32)
    packed = fa.flash_attn_varlen_func_fp8_qdq(*[x.flatten(0, 1) for x in xs], cq, ck, 193, 271, **opts)
    torch.testing.assert_close(dense[0].flatten(0, 1), packed[0], rtol=0, atol=0)
    assert dense[1].dtype == packed[1].dtype == torch.float32
    assert dense[2].numel() == packed[2].numel() == 0
    dy = torch.randn_like(dense[0])
    dg = torch.autograd.grad(dense[0], xs, dy)
    vg = torch.autograd.grad(packed[0], xs, dy.flatten(0, 1))
    for a, b in zip(dg, vg):
        # Default fused dQ uses FP32 atomics; BF16 outputs can differ at ties.
        assert (a.double() - b.double()).norm() <= 5e-4 * b.double().norm() + 1e-7


@pytest.mark.parametrize("d", [128, 256])
def test_cuda_graph_backward(d):
    torch.manual_seed(209303)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        shape = [(4096, 16), (4113, 4), (4113, 4)] if d == 128 else [(193, 8), (271, 2), (271, 2)]
        xs = [torch.randn(1, n, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
              for n, h in shape]
        opts = dict(scales(xs), causal=True)
        dy = torch.randn_like(xs[0])
        def run():
            y = fa.flash_attn_func_fp8_qdq(*xs, **opts)
            return y, *torch.autograd.grad(y, xs, dy)
        expected = run()
        assert runtime_info()["backend"] == "cuda-cpp-aot"
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        graph.replay()
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(captured[0], expected[0], rtol=0, atol=0)
    for a, b in zip(captured[1:], expected[1:]):
        assert (a.double() - b.double()).norm() <= 5e-4 * b.double().norm() + 1e-7


# Cover zero-filled padded columns against an independent FP64 STE reference.
@pytest.mark.parametrize("d,logical_k,qn,kn,hq,hk,causal", [
    (*case,37,193,4,2,True) for case in [
    (8,160),(24,160),(48,160),(64,160),(72,128),(96,128),
    (120,224),(136,160),(160,160),(192,160),(224,128),(248,128),(256,128),
]]+[(256,128,1024,1153,16,4,False),(256,128,1024,1153,16,4,True)])
def test_independent_multitile_ste(d,logical_k,qn,kn,hq,hk,causal,monkeypatch):
    torch.manual_seed(213800+d)
    xs=[torch.randn(1,n,h,d,device="cuda",dtype=torch.bfloat16,requires_grad=True)
        for n,h in ((qn,hq),(kn,hk),(kn,hk))]
    opts=scales(xs)
    native_calls=[]
    if qn>=1024:
        backend=fa._core._load_backend()
        original=backend._native_d256.forward
        def observed_native(*args,**kwargs):
            native_calls.append(True)
            return original(*args,**kwargs)
        monkeypatch.setattr(backend._native_d256,"forward",observed_native)
    y=fa.flash_attn_func_fp8_qdq(*xs,**opts,causal=causal)
    if qn>=1024:
        assert native_calls==[True], "D256 reference check must execute the native forward"
    dy=torch.randn_like(y)
    actual=torch.autograd.grad(y,xs,dy)
    ref_xs=[x.detach().double().requires_grad_() for x in xs]
    codes=[]
    for x,s in zip(ref_xs,opts.values()):
        z=x/s.double()
        rounded=z.clamp(-448,448).float().to(torch.float8_e4m3fn).double()
        codes.append((z+(rounded-z).detach()).transpose(1,2))
    q,k,v=codes
    k,v=[x.repeat_interleave(hq//hk,dim=1) for x in (k,v)]
    score=(q@k.transpose(-1,-2))*opts["query_scale"].double()*opts["key_scale"].double()*d**-.5
    if causal:
        mask=torch.arange(kn,device="cuda")[None,:]<=torch.arange(qn,device="cuda")[:,None]+kn-qn
        score=score.masked_fill(~mask,-float("inf"))
    maximum=torch.full_like(score[...,:1],-float("inf"))
    denominator=torch.zeros_like(maximum)
    numerator=torch.zeros_like(q)
    for begin in reversed(range(0,kn,logical_k)):
        part=score[...,begin:begin+logical_k]
        new_max=torch.maximum(maximum,part.amax(-1,keepdim=True)).detach()
        safe=torch.where(torch.isfinite(new_max),new_max,0.)
        rescale=(maximum-safe).exp()
        prob=(part-safe).exp()*256
        rounded=prob.float().to(torch.float8_e4m3fn).double()
        pq=prob+(rounded-prob).detach()
        denominator=denominator*rescale+prob.sum(-1,keepdim=True)
        numerator=numerator*rescale+pq@v[...,begin:begin+logical_k,:]
        maximum=new_max
    reference=(numerator/denominator*opts["value_scale"].double()).transpose(1,2)
    expected=torch.autograd.grad(reference,ref_xs,dy.double())
    for a,b in zip((y,*actual),(reference,*expected)):
        relative=(a.double()-b).norm()/b.norm()
        assert relative<0.01,relative.item()

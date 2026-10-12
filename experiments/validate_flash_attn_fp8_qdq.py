"""Validate/benchmark qdq attention against the standalone 1.0.0 release.

Uses the public entrypoints, given scales, warmup and interleaved CUDA-event timing.
This archived qualification suite is restricted to the authorized A100 GPU6.
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--baseline-package", type=Path, required=True, help="directory containing installed flash_attn_fp8_qdq 1.0.0")
parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("flash_attn_fp8_cases.json"))
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--timing-only", action="store_true")
parser.add_argument("--no-timing", action="store_true")
parser.add_argument("--max-relative-error", type=float, default=0.001, help="maximum relative L2 difference from the frozen recommended baseline")
args = parser.parse_args()
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "GPU-bf853058-3fc4-6484-e2e2-c5a4e53e12ab"
assert "FLASH_ATTN_FP8_QDQ_MMA_PTXAS" not in os.environ
import torch
import qdq.flash_attn as release
from qdq.flash_attn._core import _load_backend
from qdq.flash_attn._runtime import runtime_info
released = _load_backend()

assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
sys.path.insert(0, str(args.baseline_package))
import flash_attn_fp8_qdq as baseline
from flash_attn_fp8_qdq import _attention as original
assert baseline.__version__ == "1.0.0"
original_source = Path(original.__file__).read_bytes()
assert hashlib.sha256(original_source).hexdigest() == "e94ba79e68ddc58aa88aeffd81d2d125985e6a2e2b2c7e630f9dfd92564063e4"
args.output.parent.mkdir(parents=True, exist_ok=True)


def difference(a, b):
    if torch.equal(a, b):
        return dict(bitwise_equal=True, relative_l2=0.0, max_abs=0.0)
    error, norm, maximum = 0., 0., 0.
    a, b = a.flatten(), b.flatten()
    for offset in range(0, a.numel(), 1048576):
        x, y = a[offset:offset+1048576].double(), b[offset:offset+1048576].double()
        finite = torch.isfinite(y)
        assert torch.equal(torch.isfinite(x), finite), "Finite masks differ"
        assert torch.equal(x[~finite], y[~finite]), "Nonfinite values differ"
        dx = x[finite] - y[finite]
        error += dx.square().sum().item()
        norm += y[finite].square().sum().item()
        if dx.numel():
            maximum = max(maximum, dx.abs().max().item())
    return dict(bitwise_equal=False, relative_l2=(error/max(norm, 1e-300))**0.5, max_abs=maximum)


result = dict(runtime=runtime_info(verify_hashes=True, check_cuda=True),
              comparison="CUDA C++ migration vs frozen recommended baseline", functional=[], timing=[])
cases = json.loads(args.cases.read_text())["speed"]
pressure = [dict(name="d256_q193_k271_amp64", qlens=[193], klens=[271], d=256,
                 hq=8, hk=2, varlen=True, causal=True, family="amp64", options={})]
for n, family in [(32768, "amp64"), (65536, "amp64"), (65536, "nearconstant")]:
    pressure.append(dict(name=f"var{n}_{family}", qlens=[n], klens=[n+17], d=128,
                         hq=16, hk=4, varlen=True, causal=True, family=family, options={}))


def make(c, seed):
    gen = torch.Generator().manual_seed(seed)
    xs = []
    for index, (lengths, h) in enumerate([(c["qlens"], c["hq"]), (c["klens"], c["hk"]), (c["klens"], c["hk"])]):
        x = torch.randn(sum(lengths), h, c["d"], generator=gen).bfloat16()
        if index < 2 and c["family"] == "amp64":
            x.mul_(64)
        if index == 1 and c["family"] == "nearconstant":
            x = (1 + x / 64).bfloat16()
        if not c["varlen"]:
            x = x.reshape(len(lengths), lengths[0], h, c["d"])
        xs.append(x.cuda().requires_grad_())
    ss = [(x.detach().abs().amax().float() / 448).clamp_min(torch.finfo(torch.float32).tiny) for x in xs]
    opts = dict(c["options"], causal=c["causal"], **dict(zip(["query_scale", "key_scale", "value_scale"], ss)))
    if c["varlen"]:
        opts.update(cu_seqlens_q=torch.tensor([0, *itertools.accumulate(c["qlens"])], device="cuda", dtype=torch.int32),
                    cu_seqlens_k=torch.tensor([0, *itertools.accumulate(c["klens"])], device="cuda", dtype=torch.int32),
                    max_seqlen_q=max(c["qlens"]), max_seqlen_k=max(c["klens"]))
    dy = torch.randn(xs[0].shape, generator=gen).bfloat16().cuda()
    return xs, opts, dy


def forward(mod, c, xs, opts, aux=False):
    fn = mod.flash_attn_varlen_func_fp8_qdq if c["varlen"] else mod.flash_attn_func_fp8_qdq
    return fn(*xs, **opts, return_attn_probs=aux)


def save():
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if not args.timing_only:
    for ci, c in enumerate(cases + pressure):
        xs, opts, dy = make(c, 4091000 + ci)
        expected = forward(baseline, c, xs, opts, True)
        eg = torch.autograd.grad(expected[0], xs, dy)
        actual = forward(release, c, xs, opts, True)
        ag = torch.autograd.grad(actual[0], xs, dy)
        pairs = list(zip(["output", "lse", "dq", "dk", "dv"], [*actual[:2], *ag], [*expected[:2], *eg]))
        metrics = {name: difference(a, b) for name, a, b in pairs}
        assert all(m["relative_l2"] <= args.max_relative_error for m in metrics.values()), (c["name"], metrics)
        assert all(torch.isfinite(x).all() for x in (actual[0], *ag))
        result["functional"].append(dict(name=c["name"], seed=4091000+ci, metrics=metrics))
        save()
        print("verified", c["name"], flush=True)
        del xs, opts, dy, expected, eg, actual, ag, pairs
        gc.collect()
    result["functional_passed"] = len(result["functional"])

timed = [c for c in cases if c["name"] in ["dense4096", "var4096", "dense32768", "var32768",
          "dense65536", "var65536", "d256_var32768", "d256_var65536", "var_mixed64k"]]
if not args.no_timing:
    rng = random.Random(209991)
    for ci, c in enumerate(timed):
        samples = {label: dict(f=[], b=[], fb=[]) for label in ["baseline", "release"]}
        for seed in [4092000 + ci, 4093000 + ci]:
            xs, opts, dy = make(c, seed)
            for mod in [baseline, release]:
                for _ in range(3):
                    y = forward(mod, c, xs, opts)
                    torch.autograd.grad(y, xs, dy)
            torch.cuda.synchronize()
            for _ in range(5):
                order = [("baseline", baseline), ("release", release)]
                rng.shuffle(order)
                for label, mod in order:
                    start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                    start.record()
                    y = forward(mod, c, xs, opts)
                    middle.record()
                    grads = torch.autograd.grad(y, xs, dy)
                    end.record()
                    end.synchronize()
                    samples[label]["fb"].append(start.elapsed_time(end))
                    samples[label]["b"].append(middle.elapsed_time(end))
                    del y, grads
                    with torch.no_grad():
                        start.record()
                        y = forward(mod, c, xs, opts)
                        end.record()
                        end.synchronize()
                        samples[label]["f"].append(start.elapsed_time(end))
                    del y
            del xs, opts, dy
            gc.collect()
        med = {label: {metric: statistics.median(values) for metric, values in values_by_metric.items()}
               for label, values_by_metric in samples.items()}
        result["timing"].append(dict(name=c["name"], samples=samples, median_ms=med,
                                     release_over_baseline_fb=med["release"]["fb"] / med["baseline"]["fb"]))
        save()
        print("timed", c["name"], med, flush=True)
result["runtime_compilation"] = False
result["completed"] = True
save()

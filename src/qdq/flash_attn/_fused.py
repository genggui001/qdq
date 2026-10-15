"""FA2 fused backward dispatch and bounded workspace for recommended267."""
import importlib

import torch

_EXTENSIONS = {
    name: importlib.import_module(f"{__package__}._fp8_qdq_bwd_{name}")
    for name in ("d32", "d64", "d96", "d128_middle", "d128", "d160", "d192", "d224", "d256")
}


def select(d, maxq, maxk):
    if d == 128:
        length = min(maxq, maxk)
        if length < 2048:
            return None
        return "d128_middle" if length < 16384 else "d128"
    return f"d{d}" if d in (32, 64, 96, 160, 192, 224, 256) else None


def pack_state(t, integers):
    maxq, maxk, batch = integers[:3]
    q, k = t["q"], t["k"]
    tq, h, d = q.shape
    hk = k.shape[1]
    cq, ck = t.get("cq"), t.get("ck")
    if cq is None:
        cq = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * maxq
        ck = torch.arange(batch + 1, device=q.device, dtype=torch.int32) * maxk
    state = [q, k, t["v"], t["out"], t["dout"], t["lse"], t["dq"], t["dkp"], t["dvp"],
             torch.empty((tq + 128 * batch, h, d), device=q.device, dtype=torch.float32),
             torch.empty((h, tq + 128 * batch), device=q.device, dtype=torch.float32), cq, ck,
             torch.zeros(2, device=q.device, dtype=torch.int64)]
    state[7].zero_()
    state[8].zero_()
    state.extend([t["out32"], t["history"], t["qs"], t["ks"], t["vs"]])
    chunks = (min(maxk, int(k.shape[0])) + 127) // 128
    state.extend([torch.empty((batch, hk, d + 1), device=q.device, dtype=torch.float32),
                  torch.empty((batch, hk, chunks, 2 * d), device=q.device, dtype=torch.float32),
                  torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)])
    return state


def backward(choice, t, integers, floats):
    args = (pack_state(t, integers), integers[2], integers[0], integers[1],
            floats[0], bool(integers[7]), 0)
    if choice == "d256":
        _EXTENSIONS[choice].run(*args)
    else:
        _EXTENSIONS[choice].run(*args, True)

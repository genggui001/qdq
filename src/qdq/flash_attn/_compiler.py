"""Opt-in, per-kernel SM80 assembler optimization for the validated Triton ABI.

Configuration is read once, before the first launch. The ordinary JIT still
owns argument specialization; no global compiler or cached kernel is modified.
"""
import copy
import ctypes
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading

import torch
import triton

from ._compat import SUPPORTED_TRITON


_PTXAS_SHA256 = "7fdd01a4cf50e30746da98989c9272a907f491e6fd7fecfda14642e4375f88fb"
_FLAGS = ("-lineinfo", "-v", "--gpu-name=sm_80")
_SCHEMA = 1


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _rewrite_ptx(ptx):
    ptx, count = re.subn(r"(?m)^\.version 8\.7$", ".version 9.3", ptx)
    if count != 1 or len(re.findall(r"\.visible \.entry\s", ptx)) != 1:
        raise RuntimeError("FP8 QDQ dQ compiler expected one PTX 8.7 entry")
    if not re.search(r"(?m)^\.target sm_80\b", ptx):
        raise RuntimeError("FP8 QDQ dQ compiler only supports SM80")
    entry = ptx.index("{", ptx.index(".visible .entry")) + 1
    return ptx[:entry] + '\n\t.pragma "mma_throughput";' + ptx[entry:]


def _configure_compiler(original, wrapper_type, **wrapper_options):
    """Unset configuration returns the original JIT, without a launch wrapper."""
    tool = os.environ.get("FLASH_ATTN_FP8_QDQ_MMA_PTXAS") or str(
        Path(__file__).resolve().parent / "_tools" / "ptxas")
    if not tool:
        return original
    cache = os.environ.get("FLASH_ATTN_FP8_QDQ_MMA_CACHE_DIR")
    if not cache:
        cache = str(Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
                    / "qdq" / "flash_attn" / "mma_v1")
    return wrapper_type(original, tool, cache, **wrapper_options)


class OptimizedDQ:
    _binary_stem = "dq"

    def __init__(self, original, tool, cache_dir, *, phased=None):
        self.original = original
        self.signature = inspect.signature(original.fn)
        self.arg_names = original.arg_names
        if phased is not None and (
                inspect.signature(phased.fn) != self.signature
                or phased.arg_names != self.arg_names):
            raise ValueError("FP8 QDQ phased dQ must preserve the original kernel ABI")
        self.phased = phased
        self.tool = Path(tool).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache = {}
        self.lock = threading.RLock()
        self.pid = os.getpid()
        self.cuda = None
        self.verified = False
        # Exposed for diagnostics/tests; never used for launch decisions.
        self.stats = dict(compiles=0, disk_hits=0, loads=0)

    def _verify_tool(self):
        if self.verified:
            return
        if triton.__version__ not in SUPPORTED_TRITON:
            raise RuntimeError("FP8 QDQ dQ compiler requires a qualified Triton version")
        if not self.tool.is_file() or _sha(self.tool.read_bytes()) != _PTXAS_SHA256:
            raise RuntimeError("FLASH_ATTN_FP8_QDQ_MMA_PTXAS must point to the "
                               "verified NVIDIA Linux x86_64 PTXAS 13.3.33 binary")
        version = subprocess.check_output([str(self.tool), "--version"], text=True, timeout=10)
        if "V13.3.33" not in version:
            raise RuntimeError("Unexpected PTXAS version: " + version)
        self.verified = True

    def _context_key(self):
        if os.getpid() != self.pid:
            raise RuntimeError("FP8 QDQ CUDA state cannot be reused after fork; use spawn")
        if self.cuda is None:
            cuda = ctypes.CDLL("libcuda.so.1")
            cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            cuda.cuCtxGetCurrent.restype = ctypes.c_int
            cuda.cuCtxGetId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
            cuda.cuCtxGetId.restype = ctypes.c_int
            self.cuda = cuda
        context = ctypes.c_void_p()
        error = self.cuda.cuCtxGetCurrent(ctypes.byref(context))
        if error or not context.value:
            raise RuntimeError(f"cuCtxGetCurrent failed for FP8 QDQ: {error}")
        identity = ctypes.c_ulonglong()
        error = self.cuda.cuCtxGetId(context, ctypes.byref(identity))
        if error:
            raise RuntimeError(f"cuCtxGetId failed for FP8 QDQ: {error}")
        return (self.pid, torch.cuda.current_device(), identity.value)

    def _binary(self, base):
        self._verify_tool()
        ptx = _rewrite_ptx(base.asm["ptx"])
        identity = dict(schema=_SCHEMA, triton=triton.__version__, original_hash=base.hash,
                        ptx_sha256=_sha(ptx.encode()), tool_sha256=_PTXAS_SHA256,
                        flags=list(_FLAGS), name=base.name)
        key = _sha(json.dumps(identity, sort_keys=True).encode())
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        folder = self.cache_dir / key
        # Lock is outside the directory published below; all processes share it.
        with (self.cache_dir / (key + ".lock")).open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if folder.exists():
                try:
                    metadata = json.loads((folder / "metadata.json").read_text())
                    binary = (folder / (self._binary_stem + ".cubin")).read_bytes()
                    valid = (metadata["identity"] == identity
                             and metadata["cubin_sha256"] == _sha(binary)
                             and _sha((folder / (self._binary_stem + ".ptx")).read_bytes()) == identity["ptx_sha256"])
                except (OSError, ValueError, KeyError):
                    valid = False
                if not valid:
                    raise RuntimeError(f"Invalid FP8 QDQ compiler cache: {folder}; "
                                       "remove this entry after diagnosing the corruption")
                self.stats["disk_hits"] += 1
                return ptx, binary
            # No reader can see a partially written entry. Failed compiles retain
            # PTX and their log in a unique .failed directory for diagnosis.
            temporary = Path(tempfile.mkdtemp(prefix=key + ".tmp-", dir=self.cache_dir))
            source = temporary / (self._binary_stem + ".ptx")
            source.write_text(ptx)
            command = [str(self.tool), *_FLAGS, str(source), "-o", str(temporary / (self._binary_stem + ".cubin"))]
            try:
                done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, timeout=180)
                (temporary / "compile.log").write_text(done.stdout)
                done.check_returncode()
                binary = (temporary / (self._binary_stem + ".cubin")).read_bytes()
                (temporary / "metadata.json").write_text(json.dumps(
                    dict(identity=identity, cubin_sha256=_sha(binary), command=command), indent=2) + "\n")
                temporary.rename(folder)
            except Exception as exc:
                (temporary / "failure.txt").write_text(repr(exc) + "\n")
                failed = temporary.with_name(temporary.name + ".failed")
                temporary.rename(failed)
                raise RuntimeError(f"FP8 QDQ dQ compilation failed; diagnostics: {failed}") from exc
            self.stats["compiles"] += 1
            return ptx, binary

    @staticmethod
    def _eligible(args, meta, grid):
        # Restrict dispatch to the measured D128 causal/GQA workload. Other
        # shapes retain the original assembler; small eager calls cannot
        # amortize the extra host dispatch. No tensor data is read on the CPU.
        if (meta.get("D") != 128 or meta.get("HQ") != 16 or meta.get("HK") != 4
                or not meta.get("CAUSAL") or meta.get("DROPOUT") != 0
                or meta.get("WL") != -1 or meta.get("WR") != 0
                or meta.get("SOFTCAP") != 0 or meta.get("ALIBI")
                or callable(grid) or not args):
            return False
        minimum = 8192 if meta.get("VARLEN") else 4096
        query_tiles = grid[1 if meta.get("HEAD_FIRST") else 0]
        if query_tiles * meta.get("BM", 0) < minimum or meta.get("MAXK", 0) < minimum:
            return False
        return (triton.__version__ in SUPPORTED_TRITON
                and torch.cuda.get_device_capability(args[0].device) == (8, 0))

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            if not self._eligible(args, kwargs, grid):
                return self.original[grid](*args, **kwargs)
            # Serialize first-time JIT specialization and handle initialization.
            # Launches are outside the lock and use each calling thread's stream.
            with self.lock:
                # Keep the ordinary JIT for every fallback. The alternate uses
                # the same ABI, stream, specialization and verified cache path.
                kernel = self.original
                if self.phased is not None and all(kwargs.get(k) == 64 for k in ("BM", "BN", "LN")):
                    kernel = self.phased
                base = kernel.run(*args, grid=grid, warmup=True, **kwargs)
                if hasattr(base, "result"):
                    base = base.result()
                key = (*self._context_key(), base.hash)
                compiled = self.cache.get(key)
                if compiled is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Warm up this FP8 QDQ dQ specialization on the "
                                           "capture device/context before CUDA Graph capture")
                    ptx, binary = self._binary(base)
                    compiled = copy.copy(base)
                    compiled.module = compiled.function = compiled._run = None
                    compiled.asm = dict(base.asm, ptx=ptx, cubin=binary)
                    compiled.kernel = binary
                    compiled.hash = _sha(binary)
                    compiled._init_handles()
                    self.cache[key] = compiled
                    self.stats["loads"] += 1
            bound = self.signature.bind(*args, **{k: v for k, v in kwargs.items()
                                                if k in self.signature.parameters})
            bound.apply_defaults()
            launch_grid = grid(bound.arguments) if callable(grid) else grid
            launch_grid = tuple(launch_grid) + (1,) * (3 - len(launch_grid))
            compiled[launch_grid](*bound.arguments.values())
            return compiled
        return run


class OptimizedDKV(OptimizedDQ):
    """Same compiler/cache machinery, restricted to the split D256 kernel."""
    _binary_stem = "dkv"

    @staticmethod
    def _eligible(args, meta, grid):
        return (meta.get("D") == 256 and bool(args) and not callable(grid)
                and triton.__version__ in SUPPORTED_TRITON
                and torch.cuda.get_device_capability(args[0].device) == (8, 0))


def configure_dq_compiler(original, *, phased=None):
    return _configure_compiler(original, OptimizedDQ, phased=phased)


def configure_dkv_compiler(original):
    return _configure_compiler(original, OptimizedDKV)

#!/usr/bin/env python3
"""Build and test the complete qdq package in the three deployment environments.

Default: clean source build, isolated wheel install and all tests in each env.
Use --install to also install each verified wheel into its conda environment.
No Torch/Triton/CUDA packages are changed. GPU tests use physical GPU 6 only.
"""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ENVIRONMENTS = ("opencompass", "megatron-next-torch-29", "ms-swift-cuda-132")
PROJECT = Path(__file__).resolve().parents[1]
SOURCE_ENTRIES = ("setup.py", "pyproject.toml", "MANIFEST.in", "README.md",
                  "src", "csrc", "third_party", "docs", "tests", "experiments", "scripts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conda-root", type=Path, default=Path.home() / "miniconda3")
    parser.add_argument("--env", action="append", choices=ENVIRONMENTS,
                        help="only run selected environment(s); default: all three")
    parser.add_argument("--ptxas", type=Path, default=Path(os.environ.get(
        "QDQ_FLASH_ATTN_PTXAS", str(PROJECT / "src/qdq/flash_attn/_tools/ptxas"))))
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "dist/three-envs" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--max-jobs", type=int, default=2)
    parser.add_argument("--cache-root", type=Path, help="reuse per-environment JIT caches under this directory; native .so builds stay clean")
    parser.add_argument("--install", action="store_true", help="install into each conda env only after its full test suite passes")
    parser.add_argument("--skip-tests", action="store_true", help="build only (cannot be combined with --install)")
    parser.add_argument("--gpu-lock", type=Path, default=Path(os.environ.get(
        "QDQ_GPU_LOCK_FILE", str(Path.home() / ".cache/qdq/gpu6.lock"))))
    args = parser.parse_args()
    if args.max_jobs < 1 or (args.install and args.skip_tests):
        parser.error("--max-jobs must be positive; --install requires tests")
    args.ptxas = args.ptxas.expanduser().resolve()
    manifest = json.loads((PROJECT / "src/qdq/flash_attn/release_manifest.json").read_text())
    if not args.ptxas.is_file() or hashlib.sha256(args.ptxas.read_bytes()).hexdigest() != manifest["ptxas_sha256"]:
        parser.error("--ptxas must be the qualified NVIDIA PTXAS 13.3.33; see docs/flash_attn.md")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = list(dict.fromkeys(args.env or ENVIRONMENTS))
    result = dict(started=datetime.now().isoformat(), project=str(PROJECT),
                  output=str(output), environments={})

    def save():
        (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")

    def run(step, command, env, cwd, folder, record):
        print(f"[{folder.name}] {step}", flush=True)
        started = time.monotonic()
        log_path = folder / (step + ".log")
        with log_path.open("w") as log:
            log.write("Command: " + repr(command) + "\n")
            log.flush()
            done = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        record[step] = dict(exit_code=done.returncode, seconds=round(time.monotonic() - started, 3), log=str(log_path))
        save()
        if done.returncode:
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-25:]), flush=True)
            raise RuntimeError(f"{step} failed; see {log_path}")

    for name in selected:
        folder = output / name
        folder.mkdir()
        record = result["environments"][name] = {}
        try:
            prefix = args.conda_root.expanduser().resolve() / "envs" / name
            python = str(prefix / "bin/python")
            if not Path(python).is_file() or not (prefix / "bin/nvcc").is_file():
                raise RuntimeError(f"Missing Python or nvcc under {prefix}")
            record["python"] = python
            cache = args.cache_root.expanduser().resolve() / name if args.cache_root else folder
            record["cache_root"] = str(cache)
            source = folder / "source"
            source.mkdir()
            ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "*.egg-info", "_tools", "build_manifest.json")
            for entry in SOURCE_ENTRIES:
                src, dest = PROJECT / entry, source / entry
                if src.is_dir():
                    shutil.copytree(src, dest, ignore=ignore)
                else:
                    shutil.copy2(src, dest)
            env = dict(os.environ, PATH=str(prefix / "bin") + ":" + os.environ["PATH"],
                       CUDA_HOME=str(prefix), CC="/usr/bin/gcc", CXX="/usr/bin/g++",
                       CUDA_VISIBLE_DEVICES="", MAX_JOBS=str(args.max_jobs), TORCH_CUDA_ARCH_LIST="8.0",
                       QDQ_BUILD_FLASH_ATTN="1", QDQ_FLASH_ATTN_PTXAS=str(args.ptxas),
                       TRITON_CACHE_DIR=str(cache / "triton-cache"),
                       TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor-cache"),
                       FLASH_ATTN_FP8_QDQ_MMA_CACHE_DIR=str(cache / "mma-cache"),
                       FLASH_ATTN_FP8_QDQ_BACKEND="auto", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
            env.pop("PYTHONPATH", None)
            env.pop("FLASH_ATTN_FP8_QDQ_MMA_PTXAS", None)
            run("environment", [python, "-c", "import sys,torch,triton,json; print(json.dumps(dict(python=sys.version,torch=torch.__version__,triton=triton.__version__,cuda=torch.version.cuda),indent=2))"], env, source, folder, record)
            run("nvcc", [str(prefix / "bin/nvcc"), "--version"], env, source, folder, record)
            run("build", [python, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "--no-cache-dir", "-w", str(folder / "dist")], env, source, folder, record)
            wheels = list((folder / "dist").glob("*.whl"))
            if len(wheels) != 1:
                raise RuntimeError(f"Expected exactly one wheel, found {wheels}")
            wheel = wheels[0]
            record["wheel"] = str(wheel)
            record["wheel_sha256"] = hashlib.sha256(wheel.read_bytes()).hexdigest()
            if args.skip_tests:
                record["status"] = "built-not-tested"
                continue
            install, deps = folder / "installed", folder / "test-deps"
            run("isolated-install", [python, "-m", "pip", "install", "--no-deps", "--no-compile", "--target", str(install), str(wheel)], env, source, folder, record)
            available = subprocess.run([python, "-c", "import pytest"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if available.returncode:
                run("test-dependencies", [python, "-m", "pip", "install", "--target", str(deps), "pytest==8.4.2"], env, source, folder, record)
            uuid = subprocess.check_output(["nvidia-smi", "--id=6", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
            if not uuid.startswith("GPU-") or "\n" in uuid:
                raise RuntimeError("Could not identify physical GPU 6")
            record["gpu_uuid"] = uuid
            env.update(CUDA_VISIBLE_DEVICES=uuid, QDQ_TEST_FLASH_ATTN="1",
                       PYTHONPATH=os.pathsep.join([str(install), str(deps), str(source)]))
            env.pop("QDQ_BUILD_FLASH_ATTN", None)
            args.gpu_lock.parent.mkdir(parents=True, exist_ok=True)
            with args.gpu_lock.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                run("gpu-identity", [python, "-c", "import os,torch,qdq; assert torch.cuda.device_count()==1; p=torch.cuda.get_device_properties(0); assert str(p.uuid)==os.environ['CUDA_VISIBLE_DEVICES'].removeprefix('GPU-'); print(p); print(qdq.__file__)"], env, source, folder, record)
                run("tests", [python, "-m", "pytest", str(source / "tests"), "-o", "pythonpath=", "-ra", "--tb=short", "--junitxml=" + str(folder / "pytest.xml")], env, source, folder, record)
                suite = ET.parse(folder / "pytest.xml").getroot().find("testsuite")
                record["tests_summary"] = dict(suite.attrib)
                if int(suite.attrib["skipped"]) != 0:
                    raise RuntimeError("Full validation must not skip tests")
                run("runtime-check", [python, "-m", "qdq.flash_attn", "--check-cuda"], env, source, folder, record)
                if args.install:
                    install_env = dict(env)
                    install_env.pop("PYTHONPATH", None)
                    run("previous-install", [python, "-c", "import importlib.metadata as m; ds=[d for d in m.distributions() if d.metadata['Name'].lower()=='qdq']; print([(d.version,str(d.locate_file(''))) for d in ds])"], install_env, source, folder, record)
                    run("install", [python, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)], install_env, source, folder, record)
                    # Validate the real environment, not the isolated test target.
                    env["PYTHONPATH"] = os.pathsep.join([str(deps), str(source)])
                    run("installed-runtime", [python, "-m", "qdq.flash_attn", "--check-cuda"], env, source, folder, record)
                    run("installed-tests", [python, "-m", "pytest", str(source / "tests"), "-o", "pythonpath=", "-ra", "--tb=short", "--junitxml=" + str(folder / "installed-pytest.xml")], env, source, folder, record)
            record["status"] = "installed-and-tested" if args.install else "built-and-tested"
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            print(f"[{name}] FAILED: {exc}", file=sys.stderr, flush=True)
        finally:
            save()
    result["finished"] = datetime.now().isoformat()
    save()
    for name, record in result["environments"].items():
        print(f"{name}: {record['status']}")
    print(f"Summary: {output / 'summary.json'}")
    return int(any(r["status"] == "failed" for r in result["environments"].values()))


if __name__ == "__main__":
    sys.exit(main())

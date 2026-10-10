"""Run the same paired qualification protocol, timing only."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if "--no-timing" in sys.argv:
        raise SystemExit("--no-timing is incompatible with the benchmark entrypoint")
    sys.argv.append("--timing-only")
    runpy.run_path(str(Path(__file__).with_name("validate_flash_attn_fp8_qdq.py")), run_name="__main__")

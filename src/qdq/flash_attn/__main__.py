"""Explicit installation diagnostics: python -m qdq.flash_attn [--check-cuda]."""
import argparse
import json
from ._runtime import runtime_info

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check-cuda", action="store_true")
args = parser.parse_args()
print(json.dumps(runtime_info(verify_hashes=True, check_cuda=args.check_cuda), indent=2))

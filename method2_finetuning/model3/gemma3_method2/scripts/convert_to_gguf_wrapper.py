#!/usr/bin/env python3
"""Wrapper to quantize Gemma-3 Method 2 Model 3 to GGUF variants.

This script provides a convenient entry point for converting the fine-tuned
Gemma-3 Model 3 to GGUF formats, delegating to the canonical conversion script.

Example usage:
```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf_wrapper.py \\
  --llama-cpp-dir /opt/llama.cpp
```

Or with custom paths:
```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf_wrapper.py \\
  --llama-cpp-dir /opt/llama.cpp \\
  --model-dir models/finetuned/gemma3_method2_model3 \\
  --output-dir models/inference/gemma3_method2_model3/gguf \\
  --quant-types Q4_K_S Q4_K_M Q5_K_M \\
  --skip-awq
```
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
CANONICAL_SCRIPT = WORKSPACE_ROOT / "method2_finetuning" / "model3" / "gemma3_method2" / "scripts" / "convert_to_gguf.py"
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "models" / "finetuned" / "gemma3_method2_model3"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "inference" / "gemma3_method2_model3" / "gguf"


def main() -> None:
    """Parse arguments and delegate to canonical conversion script."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to fine-tuned HF model (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for GGUF artifacts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        required=True,
        help="Root of llama.cpp build (required)",
    )
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, help="Additional flags forwarded to conversion script.")
    args = parser.parse_args()

    if not CANONICAL_SCRIPT.exists():
        raise SystemExit(f"ERROR: Conversion script not found at {CANONICAL_SCRIPT}")

    cmd = [
        sys.executable,
        str(CANONICAL_SCRIPT),
        "--model-dir",
        str(args.model_dir),
        "--output-dir",
        str(args.output_dir),
        "--llama-cpp-dir",
        str(args.llama_cpp_dir),
    ]
    if args.extra_args:
        cmd.extend(args.extra_args)

    print(f"Running conversion script:\n  {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

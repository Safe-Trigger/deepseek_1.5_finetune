#!/usr/bin/env python3
"""Helper wrapper to quantize Method 2 Model 2 checkpoints to GGUF variants."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
CANONICAL_SCRIPT = WORKSPACE_ROOT / "scripts" / "quantization" / "quantize_model2_to_gguf.py"
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "models" / "method2" / "model2"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "method2_inference" / "model2" / "gguf"

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Path to Method 2 Model 2 HF checkpoint.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for GGUF artefacts.",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        required=True,
        help="Root of llama.cpp build (passed through to canonical quantization script).",
    )
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, help="Additional flags forwarded to the canonical script.")
    args = parser.parse_args()

    if not CANONICAL_SCRIPT.exists():
        raise SystemExit(f"Canonical quantization script not found at {CANONICAL_SCRIPT}")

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

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

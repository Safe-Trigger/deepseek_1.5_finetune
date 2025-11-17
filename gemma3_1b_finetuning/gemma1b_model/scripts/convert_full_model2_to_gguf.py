#!/usr/bin/env python3
"""Convert the fully fine-tuned Gemma3 Method2 Model2 checkpoint into GGUF variants.

This utility exports the HF model stored in ``models/finetuned/gemma3_method2_model2``
into a base GGUF file plus a curated set of K-block quantizations compatible with
llama.cpp (base, Q2_K, Q3_K_L, Q3_K_M, Q4_K_M, Q4_K_S, Q5_K_M).
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "models" / "finetuned" / "gemma3_method2_model2"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "inference" / "gemma3_method2_model2" / "gguf"
DEFAULT_MODEL_NAME = "gemma3_method2_model2"
DEFAULT_LLAMA_CPP_DIR = (
    Path(os.environ["LLAMA_CPP_PATH"]).expanduser()
    if "LLAMA_CPP_PATH" in os.environ
    else None
)
DEFAULT_QUANT_TYPES = (
    "Q2_K",
    "Q3_K_L",
    "Q3_K_M",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    """Execute a subprocess while logging the command."""
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def resolve_script(base_dir: Path, script_name: str) -> Path:
    """Locate a llama.cpp helper script allowing dash/underscore variants."""
    variants = {script_name, script_name.replace("-", "_")}
    for variant in variants:
        for candidate in (base_dir / variant, base_dir / "scripts" / variant):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"{script_name} not found under {base_dir}")


def find_quantize_binary(llama_cpp_dir: Path) -> Path:
    """Find the llama.cpp quantize executable."""
    candidates = [
        llama_cpp_dir / "build" / "bin" / "quantize",
        llama_cpp_dir / "build" / "bin" / "quantize.exe",
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "quantize",
        llama_cpp_dir / "llama-quantize",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "quantize binary not found; build llama.cpp via 'cmake -S . -B build && cmake --build build -j'"
    )


def convert_to_base_gguf(
    model_dir: Path,
    llama_cpp_dir: Path,
    out_file: Path,
    model_name: str,
    precision: str,
    force: bool,
) -> None:
    """Export the HF checkpoint to an unquantized GGUF file."""
    if out_file.exists() and not force:
        logging.info("Base GGUF already exists at %s; skipping", out_file)
        return

    script_path = resolve_script(llama_cpp_dir, "convert-hf-to-gguf.py")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script_path),
        str(model_dir),
        "--outfile",
        str(out_file),
        "--outtype",
        precision.lower(),
        "--model-name",
        model_name,
    ]
    run_cmd(cmd)
    logging.info("Base GGUF created at %s", out_file)


def quantize_variants(
    quant_types: Iterable[str],
    quantize_bin: Path,
    base_gguf: Path,
    output_root: Path,
    model_name: str,
    force: bool,
) -> None:
    """Produce quantized GGUF copies using llama.cpp's quantize binary."""
    if not base_gguf.exists():
        raise FileNotFoundError(f"Base GGUF not found at {base_gguf}; run conversion first")

    for qtype in quant_types:
        out_dir = output_root / qtype
        out_file = out_dir / f"{model_name}.{qtype}.gguf"
        if out_file.exists() and not force:
            logging.info("%s already exists at %s; skipping", qtype, out_file)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(quantize_bin), str(base_gguf), str(out_file), qtype]
        run_cmd(cmd)
        logging.info("Generated %s quantization at %s", qtype, out_file)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to the HF checkpoint (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for GGUF exports (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Name embedded in GGUF metadata",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP_DIR,
        help="Path to llama.cpp checkout (or set LLAMA_CPP_PATH)",
    )
    parser.add_argument(
        "--base-precision",
        choices=["f32", "f16", "bf16"],
        default="f16",
        help="Precision for the base GGUF before quantization",
    )
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=list(DEFAULT_QUANT_TYPES),
        help="K-block quantizations to emit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing artifacts",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.llama_cpp_dir is None:
        raise SystemExit("Provide --llama-cpp-dir or set LLAMA_CPP_PATH before running this script")

    llama_cpp_dir = args.llama_cpp_dir.expanduser().resolve()
    if not llama_cpp_dir.exists():
        raise SystemExit(f"llama.cpp directory not found: {llama_cpp_dir}")

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.exists():
        raise SystemExit(f"Model directory not found: {model_dir}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    base_dir = output_dir / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    precision_label = args.base_precision.upper()
    base_out = base_dir / f"{args.model_name}.{precision_label}.gguf"

    convert_to_base_gguf(
        model_dir,
        llama_cpp_dir,
        base_out,
        args.model_name,
        args.base_precision,
        args.force,
    )

    quantize_bin = find_quantize_binary(llama_cpp_dir)
    quantize_variants(
        args.quant_types,
        quantize_bin,
        base_out,
        output_dir,
        args.model_name,
        args.force,
    )

    logging.info("Conversion complete. Artifacts stored in %s", output_dir)


if __name__ == "__main__":
    main()

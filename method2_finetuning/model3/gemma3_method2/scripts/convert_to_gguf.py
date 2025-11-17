#!/usr/bin/env python3
"""Convert the fine-tuned Gemma-3 Method 2 Model 3 HF checkpoint to GGUF variants.

This script converts the fine-tuned model from models/finetuned/gemma3_method2_model3
to multiple GGUF formats with different quantization levels:
- Base GGUF (F16 or F32) via `convert-hf-to-gguf.py` from llama.cpp
- K-block quantized variants (Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_0)
- Optional AWQ 4-bit quantization

Output structure:
  models/
    inference/
      gemma3_method2_model3/
        gguf/
          base/
            gemma3_method2_model3.F16.gguf
          Q2_K/
            gemma3_method2_model3.Q2_K.gguf
          Q3_K_S/
            gemma3_method2_model3.Q3_K_S.gguf
          ... (more quantization variants)
          AWQ/
            gemma3_method2_model3.AWQ.gguf

Example usage:
```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \\
  --llama-cpp-dir /opt/llama.cpp \\
  --model-dir models/finetuned/gemma3_method2_model3 \\
  --output-dir models/inference/gemma3_method2_model3/gguf
```

To skip AWQ:
```bash
python ... --skip-awq
```

To use custom quantization types:
```bash
python ... --quant-types Q4_K_S Q4_K_M Q5_K_M
```

Note: Supported quantization types depend on your llama.cpp build. Common types are:
Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K, Q8_0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "models" / "finetuned" / "gemma3_method2_model3"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "inference" / "gemma3_method2_model3" / "gguf"
DEFAULT_CALIBRATION_PATH = WORKSPACE_ROOT / "data" / "gemma3_train.jsonl"
DEFAULT_MODEL_NAME = "gemma3_method2_model3"

# Comprehensive set of quantization types; adjust as needed for your use case
# Note: Supported types depend on your llama.cpp build
DEFAULT_K_QUANTS = (
    "Q2_K",      # Smallest, lowest quality (3-bit equivalent)
    #"Q3_K_S",    # Small, low quality
    "Q3_K_M",    # Small, medium quality
    "Q3_K_L",    # Small, high quality
    "Q4_K_S",    # Medium-small, good quality
    "Q4_K_M",    # Medium, good quality (popular)
    #"Q5_K_S",    # Medium-large, high quality
    "Q5_K_M",    # Medium-large, high quality (popular)
    #"Q6_K",      # Large, very high quality
    #"Q8_0",      # 8-bit, highest quality
)

DEFAULT_LLAMA_CPP_DIR = (
    Path(os.environ["LLAMA_CPP_PATH"]).expanduser()
    if "LLAMA_CPP_PATH" in os.environ
    else None
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    """Execute a shell command, logging it first."""
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def resolve_script(base_dir: Path, script_name: str) -> Path:
    """Find conversion script in llama.cpp directory."""
    variants = {script_name, script_name.replace("-", "_")}
    candidates = []
    for variant in variants:
        candidates.extend([
            base_dir / variant,
            base_dir / "scripts" / variant,
        ])
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"{script_name} not found under {base_dir}")


def find_quantize_binary(llama_cpp_dir: Path) -> Path:
    """Locate the quantize binary in llama.cpp build directory."""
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
        f"quantize binary not found in {llama_cpp_dir}. "
        "Build llama.cpp with: cmake -S . -B build && cmake --build build -j"
    )


def convert_to_base_gguf(
    model_dir: Path,
    llama_cpp_dir: Path,
    out_file: Path,
    model_name: str,
    precision: str,
    force: bool,
) -> None:
    """Convert HF model to base GGUF using llama.cpp's convert-hf-to-gguf.py."""
    if out_file.exists() and not force:
        logging.info("Base GGUF already exists at %s; skipping conversion.", out_file)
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
    logging.info("Successfully converted to base GGUF: %s", out_file)


def quantize_variants(
    quant_types: Iterable[str],
    quantize_bin: Path,
    base_gguf: Path,
    output_root: Path,
    model_name: str,
    force: bool,
) -> None:
    """Quantize base GGUF into multiple K-block variants using llama.cpp quantize."""
    for qtype in quant_types:
        out_dir = output_root / qtype
        out_file = out_dir / f"{model_name}.{qtype}.gguf"

        if out_file.exists() and not force:
            logging.info("%s already exists at %s; skipping.", qtype, out_file)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(quantize_bin), str(base_gguf), str(out_file), qtype]
        run_cmd(cmd)
        logging.info("Successfully quantized to %s: %s", qtype, out_file)


def load_calibration_samples(calib_path: Path, limit: int) -> List[str]:
    """Load calibration samples from a JSONL file for AWQ quantization."""
    samples: List[str] = []
    if not calib_path.exists():
        logging.warning("Calibration path %s not found; proceeding without samples.", calib_path)
        return samples

    with calib_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if len(samples) >= limit:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Extract text from various possible formats
            if "messages" in record:
                messages = record.get("messages", [])
                text_parts = [msg.get("content", "") for msg in messages]
                text = "\n\n".join(part.strip() for part in text_parts if part)
            elif "text" in record:
                text = record.get("text", "")
            else:
                text = json.dumps(record)

            if text:
                samples.append(text)

    logging.info("Loaded %d calibration samples from %s", len(samples), calib_path)
    return samples


def run_awq(
    model_dir: Path,
    llama_cpp_dir: Path,
    output_root: Path,
    model_name: str,
    args: argparse.Namespace,
) -> None:
    """Quantize to AWQ format and convert to GGUF."""
    out_dir = output_root / "AWQ"
    out_file = out_dir / f"{model_name}.AWQ.gguf"

    if out_file.exists() and not args.force:
        logging.info("AWQ GGUF already exists at %s; skipping.", out_file)
        return

    try:
        from autoawq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "autoawq and transformers must be installed for AWQ export. "
            "Install with: pip install autoawq transformers"
        ) from exc

    calib_samples = load_calibration_samples(args.calib_path, args.calib_samples)
    if not calib_samples:
        raise RuntimeError(
            f"No calibration samples loaded from {args.calib_path}. "
            "Provide --calib-path with a JSONL file containing representative training data."
        )

    logging.info("Loading tokenizer from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=args.trust_remote_code,
        use_fast=not args.force_slow_tokenizer,
    )

    logging.info("Loading model for AWQ quantization (this may take a few minutes)")
    model = AutoAWQForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=args.trust_remote_code,
        use_safetensors=True,
    )

    quant_config = {
        "zero_point": not args.awq_disable_zero_point,
        "q_group_size": args.awq_group_size,
        "w_bits": 4,
        "version": args.awq_version,
    }
    if args.awq_clip_scale is not None:
        quant_config["awq_clip"] = args.awq_clip_scale

    logging.info(
        "Quantizing model with AWQ (group size %d, version %s, zero-point %s)",
        args.awq_group_size,
        args.awq_version,
        not args.awq_disable_zero_point,
    )
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=calib_samples,
        cache_examples_on_gpu=not args.awq_cache_on_cpu,
        batch_size=args.awq_calib_batch_size,
        max_seq_len=args.awq_calib_seq_len,
    )

    awq_tmp = output_root / "_awq_tmp"
    if awq_tmp.exists() and args.force:
        shutil.rmtree(awq_tmp)
    awq_tmp.mkdir(parents=True, exist_ok=True)

    logging.info("Saving AWQ quantized model to temporary directory: %s", awq_tmp)
    model.save_quantized(awq_tmp)
    tokenizer.save_pretrained(awq_tmp)

    convert_script = resolve_script(llama_cpp_dir, "convert-awq-to-gguf.py")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(convert_script),
        str(awq_tmp),
        "--outfile",
        str(out_file),
        "--model-name",
        model_name,
    ]
    logging.info("Converting AWQ to GGUF")
    run_cmd(cmd)
    logging.info("Successfully created AWQ GGUF: %s", out_file)

    if not args.keep_awq_artifacts:
        logging.info("Cleaning up temporary AWQ directory: %s", awq_tmp)
        shutil.rmtree(awq_tmp)
    else:
        logging.info("Keeping AWQ artifacts at: %s", awq_tmp)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Core arguments
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to the fine-tuned HF model (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for GGUF artifacts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Model name encoded into GGUF metadata (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP_DIR,
        help="Path to llama.cpp checkout (or set LLAMA_CPP_PATH environment variable)",
    )

    # Base GGUF options
    parser.add_argument(
        "--base-precision",
        choices=["f32", "f16", "bf16"],
        default="f16",
        help="Precision for base GGUF before quantization (default: f16)",
    )

    # Quantization options
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=list(DEFAULT_K_QUANTS),
        help=f"K-block quantization variants to create (default: {' '.join(DEFAULT_K_QUANTS)})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing GGUF files",
    )

    # AWQ options
    parser.add_argument(
        "--skip-awq",
        action="store_true",
        help="Skip AWQ quantization (faster, but no AWQ variant)",
    )
    parser.add_argument(
        "--calib-path",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Path to JSONL file for AWQ calibration (default: {DEFAULT_CALIBRATION_PATH})",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=128,
        help="Number of samples to load for AWQ calibration (default: 128)",
    )
    parser.add_argument(
        "--awq-group-size",
        type=int,
        default=128,
        help="Group size for AWQ quantization (default: 128)",
    )
    parser.add_argument(
        "--awq-version",
        type=str,
        default="GEMM",
        help="AWQ backend version: GEMM or GEMV (default: GEMM)",
    )
    parser.add_argument(
        "--awq-calib-batch-size",
        type=int,
        default=16,
        help="Batch size during AWQ calibration (default: 16)",
    )
    parser.add_argument(
        "--awq-calib-seq-len",
        type=int,
        default=1536,
        help="Sequence length for AWQ calibration (default: 1536)",
    )
    parser.add_argument(
        "--awq-clip-scale",
        type=float,
        default=None,
        help="Optional AWQ clipping factor (default: None)",
    )
    parser.add_argument(
        "--awq-disable-zero-point",
        action="store_true",
        help="Disable zero-point optimization in AWQ",
    )
    parser.add_argument(
        "--awq-cache-on-cpu",
        action="store_true",
        help="Store AWQ calibration cache on CPU (slower but less VRAM)",
    )
    parser.add_argument(
        "--keep-awq-artifacts",
        action="store_true",
        help="Keep intermediate AWQ quantized model after GGUF conversion",
    )
    parser.add_argument(
        "--force-slow-tokenizer",
        action="store_true",
        help="Use slow tokenizer implementation (for compatibility)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading model and tokenizer",
    )

    # Logging
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Set up logging
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.getLogger().setLevel(log_level)

    # Validate paths
    if args.llama_cpp_dir is None:
        raise SystemExit(
            "ERROR: Provide --llama-cpp-dir or set LLAMA_CPP_PATH environment variable "
            "to point to your llama.cpp checkout."
        )

    model_dir = args.model_dir.resolve()
    output_dir = args.output_dir.resolve()
    llama_cpp_dir = args.llama_cpp_dir.resolve()

    if not model_dir.exists():
        raise SystemExit(f"ERROR: Model directory not found: {model_dir}")

    if not llama_cpp_dir.exists():
        raise SystemExit(f"ERROR: llama.cpp directory not found: {llama_cpp_dir}")

    logging.info("=" * 80)
    logging.info("GGUF Conversion Pipeline for Gemma-3 Method 2 Model 3")
    logging.info("=" * 80)
    logging.info("Model directory:      %s", model_dir)
    logging.info("Output directory:     %s", output_dir)
    logging.info("llama.cpp directory:  %s", llama_cpp_dir)
    logging.info("Base precision:       %s", args.base_precision)
    logging.info("Quantization types:   %s", ", ".join(args.quant_types))
    logging.info("Include AWQ:          %s", not args.skip_awq)
    logging.info("=" * 80)

    # Step 1: Convert to base GGUF
    base_dir = output_dir / "base"
    base_file = base_dir / f"{args.model_name}.{args.base_precision.upper()}.gguf"

    logging.info("[1/3] Converting HF model to base GGUF (precision: %s)", args.base_precision)
    convert_to_base_gguf(model_dir, llama_cpp_dir, base_file, args.model_name, args.base_precision, args.force)

    # Step 2: Quantize to K-block variants
    logging.info("[2/3] Quantizing to K-block variants")
    quantize_bin = find_quantize_binary(llama_cpp_dir)
    logging.info("Found quantize binary at: %s", quantize_bin)
    quantize_variants(args.quant_types, quantize_bin, base_file, output_dir, args.model_name, args.force)

    # Step 3: AWQ quantization (optional)
    if not args.skip_awq:
        logging.info("[3/3] Quantizing to AWQ format")
        run_awq(model_dir, llama_cpp_dir, output_dir, args.model_name, args)
    else:
        logging.info("[3/3] AWQ quantization skipped by user")

    logging.info("=" * 80)
    logging.info("SUCCESS! All GGUF artifacts are available at:")
    logging.info("  %s", output_dir)
    logging.info("=" * 80)
    logging.info("Summary of generated variants:")
    for variant_dir in sorted(output_dir.iterdir()):
        if variant_dir.is_dir() and variant_dir.name != "_awq_tmp":
            for gguf_file in variant_dir.glob("*.gguf"):
                size_mb = gguf_file.stat().st_size / (1024 ** 2)
                logging.info("  %-20s %8.1f MB  %s", variant_dir.name, size_mb, gguf_file.name)


if __name__ == "__main__":
    main()

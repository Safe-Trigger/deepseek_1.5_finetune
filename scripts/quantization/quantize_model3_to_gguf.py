#!/usr/bin/env python3
"""Quantize the finetuned Model 3 weights into multiple GGUF variants.

This mirrors the Model 2 export workflow but targets the Model 3 anonymization
checkpoint. It produces:
- A base floating-point GGUF (default F16) via `convert-hf-to-gguf.py`.
- Selected K-block quantized variants using llama.cpp `quantize`.
- (Optional) an AWQ GGUF via AutoAWQ + `convert-awq-to-gguf.py`.

Example usage:
```
python scripts/quantization/quantize_model3_to_gguf.py \
  --llama-cpp-dir /opt/llama.cpp \
  --model-dir models/finetuned/deepseek-r1-1p5b-model3 \
  --output-dir models/inference/deepseek-r1-1p5b-model3/gguf \
  --skip-awq
```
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

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "models" / "finetuned" / "deepseek-r1-1p5b-model3"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "inference" / "deepseek-r1-1p5b-model3" / "gguf"
DEFAULT_CALIBRATION_PATH = WORKSPACE_ROOT / "data" / "model3_train.jsonl"
DEFAULT_MODEL_NAME = "deepseek-r1-1p5b-model3"
SUPPORTED_QUANT_TYPES = ("Q4_K_S", "Q4_K_M", "Q4_K_L", "Q4_K_DQ", "Q5_K_M", "Q6_K")
DEFAULT_K_QUANTS = ("Q4_K_S", "Q4_K_M", "Q5_K_M", "Q6_K")
DEFAULT_LLAMA_CPP_DIR = (
    Path(os.environ["LLAMA_CPP_PATH"]).expanduser()
    if "LLAMA_CPP_PATH" in os.environ
    else None
)


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def resolve_script(base_dir: Path, script_name: str) -> Path:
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
        "quantize binary not found. Build llama.cpp (cmake -S . -B build && cmake --build build -j)."
    )


def convert_to_base_gguf(
    model_dir: Path,
    llama_cpp_dir: Path,
    out_file: Path,
    model_name: str,
    precision: str,
    force: bool,
) -> None:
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


def quantize_variants(
    quant_types: Iterable[str],
    quantize_bin: Path,
    base_gguf: Path,
    output_root: Path,
    model_name: str,
    force: bool,
) -> None:
    for qtype in quant_types:
        out_dir = output_root / qtype
        out_file = out_dir / f"{model_name}.{qtype}.gguf"
        if out_file.exists() and not force:
            logging.info("%s already exists at %s; skipping.", qtype, out_file)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(quantize_bin), str(base_gguf), str(out_file), qtype]
        run_cmd(cmd)


def load_calibration_samples(calib_path: Path, limit: int) -> List[str]:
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
            messages = record.get("messages", [])
            text_parts = [msg.get("content", "") for msg in messages]
            text = "\n\n".join(part.strip() for part in text_parts if part)
            if text:
                samples.append(text)
    return samples


def run_awq(
    model_dir: Path,
    llama_cpp_dir: Path,
    output_root: Path,
    model_name: str,
    args: argparse.Namespace,
) -> None:
    out_dir = output_root / "AWQ"
    out_file = out_dir / f"{model_name}.AWQ.gguf"
    if out_file.exists() and not args.force:
        logging.info("AWQ GGUF already exists at %s; skipping.", out_file)
        return

    try:
        from autoawq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "autoawq and transformers must be installed for AWQ export (pip install autoawq transformers)."
        ) from exc

    calib_samples = load_calibration_samples(args.calib_path, args.calib_samples)
    if not calib_samples:
        raise RuntimeError(
            "No calibration samples loaded. Provide --calib-path with representative conversations."
        )
    logging.info("Loaded %d calibration samples for AWQ.", len(calib_samples))

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=args.trust_remote_code,
        use_fast=not args.force_slow_tokenizer,
    )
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

    logging.info("Quantizing model with AWQ (group size %s, version %s)", args.awq_group_size, args.awq_version)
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
    run_cmd(cmd)

    if not args.keep_awq_artifacts:
        shutil.rmtree(awq_tmp)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize Model 3 finetuned checkpoint to GGUF variants.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Path to the finetuned HF model.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Destination directory for GGUFs.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Name encoded into GGUF metadata.")
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP_DIR,
        help="Path to local llama.cpp checkout (or set LLAMA_CPP_PATH).",
    )
    parser.add_argument("--base-precision", choices=["f32", "f16", "bf16"], default="f16", help="Base GGUF precision.")
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=list(DEFAULT_K_QUANTS),
        choices=list(SUPPORTED_QUANT_TYPES),
        help="K-block quantization variants to emit.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing artefacts.")
    parser.add_argument("--skip-awq", action="store_true", help="Disable AWQ conversion.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")

    # AWQ options
    parser.add_argument("--calib-path", type=Path, default=DEFAULT_CALIBRATION_PATH, help="Calibration jsonl for AWQ.")
    parser.add_argument("--calib-samples", type=int, default=128, help="Number of calibration samples to load.")
    parser.add_argument("--awq-group-size", type=int, default=128, help="Group size for AWQ quantization.")
    parser.add_argument("--awq-version", type=str, default="GEMM", help="AWQ backend version.")
    parser.add_argument("--awq-calib-batch-size", type=int, default=16, help="Batch size during AWQ calibration.")
    parser.add_argument("--awq-calib-seq-len", type=int, default=1536, help="Sequence length for AWQ calibration.")
    parser.add_argument("--awq-clip-scale", type=float, default=None, help="Optional AWQ clipping factor.")
    parser.add_argument("--awq-disable-zero-point", action="store_true", help="Disable zero-point usage in AWQ.")
    parser.add_argument("--awq-cache-on-cpu", action="store_true", help="Store calibration cache on CPU (less VRAM, slower).")
    parser.add_argument("--keep-awq-artifacts", dest="keep_awq_artifacts", action="store_true", help="Keep intermediate AWQ outputs.")
    parser.add_argument("--force-slow-tokenizer", action="store_true", help="Use slow tokenizer implementation for AWQ.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Forward trust_remote_code=True to loaders.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="[%(levelname)s] %(message)s")

    if args.llama_cpp_dir is None:
        raise SystemExit("Provide --llama-cpp-dir or set LLAMA_CPP_PATH to your llama.cpp checkout.")

    model_dir = args.model_dir.resolve()
    output_dir = args.output_dir.resolve()
    llama_cpp_dir = args.llama_cpp_dir.resolve()

    base_dir = output_dir / "base"
    base_file = base_dir / f"{args.model_name}.{args.base_precision.upper()}.gguf"
    logging.info("Converting HF model at %s to base GGUF %s", model_dir, base_file)
    convert_to_base_gguf(model_dir, llama_cpp_dir, base_file, args.model_name, args.base_precision, args.force)

    quantize_bin = find_quantize_binary(llama_cpp_dir)
    logging.info("Quantizing GGUF variants via %s", quantize_bin)
    quantize_variants(args.quant_types, quantize_bin, base_file, output_dir, args.model_name, args.force)

    if not args.skip_awq:
        logging.info("Starting AWQ quantization")
        run_awq(model_dir, llama_cpp_dir, output_dir, args.model_name, args)
    else:
        logging.info("AWQ quantization skipped by user request")

    logging.info("Done. Artefacts available under %s", output_dir)


if __name__ == "__main__":
    main()

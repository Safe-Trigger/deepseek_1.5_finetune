#!/usr/bin/env python3
"""Quantize the finetuned Model 1 weights into several GGUF variants.

Workflow:
1. Convert the HuggingFace checkpoint into a floating-point GGUF (default F16).
2. Produce K-block quantizations (default: Q4_K_S/Q4_K_M/Q5_K_S/Q5_K_M/Q6_K).
3. Optionally run 4-bit AWQ quantization and export the resulting GGUF.

Prerequisites:
- llama.cpp cloned and compiled (`cmake -S . -B build && cmake --build build -j`).
- `convert-hf-to-gguf.py` and `convert-awq-to-gguf.py` available in that checkout.
- `autoawq` + `transformers` installed for the AWQ pass (`pip install autoawq transformers`).
- GPU recommended for AWQ.

Example:
    python scripts/quantization/quantize_model1_to_gguf.py \
        --llama-cpp-dir /opt/llama.cpp \
        --model-dir models/finetuned/deepseek-r1-1p5b-model1 \
        --output-dir models/inference/deepseek-r1-1p5b-model1/gguf
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = WORKSPACE_ROOT / "models" / "finetuned" / "deepseek-r1-1p5b-model1"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "inference" / "deepseek-r1-1p5b-model1" / "gguf"
DEFAULT_CALIBRATION_PATH = WORKSPACE_ROOT / "data" / "train.jsonl"
DEFAULT_LLAMA_CPP_DIR = (
    Path(os.environ["LLAMA_CPP_PATH"]).expanduser()
    if "LLAMA_CPP_PATH" in os.environ
    else None
)
DEFAULT_MODEL_NAME = "deepseek-r1-1p5b-model1"
DEFAULT_K_QUANTS = (
    "Q4_K_S",
    "Q4_K_M",
    "Q4_K_L",
    "Q4_K_DQ",
    "Q5_K_S",
    "Q5_K_M",
    "Q6_K",
)


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def resolve_script(base_dir: Path, script_name: str) -> Path:
    variants = {script_name, script_name.replace("-", "_")}
    candidates: List[Path] = []
    for variant in variants:
        candidates.extend(
            [
                base_dir / variant,
                base_dir / "scripts" / variant,
            ]
        )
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
    out_precision: str,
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
        "--outtype",
        out_precision.lower(),
        "--outfile",
        str(out_file),
        "--model-name",
        model_name,
    ]
    run_cmd(cmd)


def get_supported_quant_types(quantize_bin: Path) -> set[str]:
    try:
        proc = subprocess.run(
            [str(quantize_bin), "--help"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:  # pragma: no cover - subprocess guard
        logging.warning("Unable to query %s for supported quant types: %s", quantize_bin, exc)
        return set()
    help_text = proc.stdout or ""

    capture = False
    supported: set[str] = set()
    for raw_line in help_text.splitlines():
        line = raw_line.strip()
        if not capture:
            if line.startswith("Allowed quantization types"):
                capture = True
            continue
        if not line:
            continue
        match = re.search(r"\bor\s+([A-Z0-9_]+)", line)
        if match:
            supported.add(match.group(1))
            continue
        fallback = re.match(r"([A-Z0-9_]+)\s*:", line)
        if fallback:
            supported.add(fallback.group(1))
    return supported


def quantize_variants(
    quant_types: Iterable[str],
    quantize_bin: Path,
    base_gguf: Path,
    output_root: Path,
    model_name: str,
    force: bool,
) -> None:
    quant_list = list(quant_types)
    supported = get_supported_quant_types(quantize_bin)
    if supported:
        unsupported = sorted(q for q in quant_list if q not in supported)
        if unsupported:
            raise RuntimeError(
                "The quantize binary at %s does not support %s. Update llama.cpp or adjust --quant-types."
                % (quantize_bin, ", ".join(unsupported))
            )
    else:
        logging.warning("Could not determine supported quant types for %s; attempting requested types.", quantize_bin)

    for qtype in quant_list:
        out_dir = output_root / qtype
        out_file = out_dir / f"{model_name}.{qtype}.gguf"
        if out_file.exists() and not force:
            logging.info("%s already exists at %s; skipping.", qtype, out_file)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(quantize_bin), str(base_gguf), str(out_file), qtype]
        run_cmd(cmd)


def load_calibration_samples(calib_path: Path, sample_limit: int) -> List[str]:
    samples: List[str] = []
    if not calib_path.exists():
        logging.warning("Calibration path %s not found; no samples loaded.", calib_path)
        return samples
    with calib_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(samples) >= sample_limit:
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


def run_awq_quantization(
    model_dir: Path,
    llama_cpp_dir: Path,
    output_dir: Path,
    model_name: str,
    args: argparse.Namespace,
) -> None:
    out_dir = output_dir / "AWQ"
    out_file = out_dir / f"{model_name}.AWQ.gguf"
    if out_file.exists() and not args.force:
        logging.info("AWQ GGUF already exists at %s; skipping.", out_file)
        return

    try:
        import torch
        from transformers import AutoTokenizer
        import transformers.activations as hf_activations
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError("transformers and torch are required for AWQ quantization. Install via `pip install transformers torch`."
        ) from exc

    if not hasattr(hf_activations, "PytorchGELUTanh"):
        class PytorchGELUTanh(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.gelu(x, approximate="tanh")

        hf_activations.PytorchGELUTanh = PytorchGELUTanh

    try:
        from autoawq import AutoAWQForCausalLM
    except ImportError:
        try:
            from awq import AutoAWQForCausalLM  # older package name
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "autoawq (or awq) is required for AWQ quantization. Install via `pip install autoawq`."
            ) from exc

    calib_samples = load_calibration_samples(args.calib_path, args.calib_samples)
    if not calib_samples:
        raise RuntimeError(
            "No calibration samples available for AWQ. Provide --calib-path pointing to a jsonl file with conversations."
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
    )

    quant_config = {
        "zero_point": not args.awq_disable_zero_point,
        "q_group_size": args.awq_group_size,
        "w_bit": 4,
        "version": args.awq_version,
    }
    if args.awq_clip_scale is not None:
        quant_config["awq_clip"] = args.awq_clip_scale

    logging.info("Quantizing model with AWQ (group_size=%s, version=%s).", args.awq_group_size, args.awq_version)
    quant_kwargs = {
        "quant_config": quant_config,
        "calib_data": calib_samples,
        "max_calib_samples": len(calib_samples),
        "max_calib_seq_len": args.awq_calib_seq_len,
    }

    sig = inspect.signature(model.quantize)
    supported_params = set(sig.parameters.keys())
    filtered_kwargs = {k: v for k, v in quant_kwargs.items() if k in supported_params}

    if args.awq_cache_on_cpu:
        logging.info("AWQ backend does not expose cache toggles; proceeding with default calibration caching behavior.")

    model.quantize(tokenizer, **filtered_kwargs)

    awq_tmp = output_dir / "_awq_tmp"
    if awq_tmp.exists() and args.force:
        shutil.rmtree(awq_tmp)
    awq_tmp.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(awq_tmp))
    tokenizer.save_pretrained(awq_tmp)

    try:
        convert_script = resolve_script(llama_cpp_dir, "convert-awq-to-gguf.py")
    except FileNotFoundError:
        final_awq_dir = out_dir
        if final_awq_dir.exists():
            shutil.rmtree(final_awq_dir)
        awq_tmp.rename(final_awq_dir)
        logging.warning(
            "convert-awq-to-gguf.py not found under %s; kept raw AWQ export at %s",
            llama_cpp_dir,
            final_awq_dir,
        )
        logging.warning("Fetch the converter script from the llama.cpp repo to create an AWQ GGUF file.")
        return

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
    parser = argparse.ArgumentParser(description="Quantize Model 1 into multiple GGUF variants.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Path to the finetuned HF model")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Destination directory for GGUF exports")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Model name used in GGUF metadata")
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP_DIR,
        help="Path to a local llama.cpp checkout (override LLAMA_CPP_PATH)",
    )
    parser.add_argument(
        "--base-precision",
        choices=["f32", "f16", "bf16"],
        default="f16",
        help="Floating-point precision for the base GGUF that feeds quantization",
    )
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=list(DEFAULT_K_QUANTS),
        help="K-block quantization targets to generate",
    )
    parser.add_argument(
        "--skip-k-quants",
        action="store_true",
        help="Disable K-block quantization pass and only run AWQ",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing artifacts if present")
    parser.add_argument("--log-level", default="INFO", help="Logging level (e.g. INFO, DEBUG)")

    # AWQ specific options
    parser.add_argument("--skip-awq", action="store_true", help="Disable the AWQ quantization pass")
    parser.add_argument("--calib-path", type=Path, default=DEFAULT_CALIBRATION_PATH, help="Calibration jsonl for AWQ")
    parser.add_argument("--calib-samples", type=int, default=128, help="Number of calibration samples to load")
    parser.add_argument("--awq-group-size", type=int, default=128, help="Group size for AWQ quantization")
    parser.add_argument("--awq-version", type=str, default="GEMM", help="AWQ backend version (e.g. GEMM or GEMV)")
    parser.add_argument("--awq-calib-batch-size", type=int, default=16, help="Batch size for AWQ calibration")
    parser.add_argument("--awq-calib-seq-len", type=int, default=1536, help="Sequence length padding for AWQ calibration")
    parser.add_argument("--awq-clip-scale", type=float, default=None, help="Optional AWQ clipping scale override")
    parser.add_argument(
        "--awq-disable-zero-point",
        action="store_true",
        help="Disable zero-point usage during AWQ quantization",
    )
    parser.add_argument(
        "--awq-cache-on-cpu",
        action="store_true",
        help="Keep calibration cache on CPU instead of GPU (reduces VRAM, slower)",
    )
    parser.add_argument(
        "--keep-awq-artifacts",
        action="store_true",
        help="Retain intermediate AWQ checkpoint directory for inspection",
    )
    parser.add_argument(
        "--force-slow-tokenizer",
        action="store_true",
        help="Force use of the slow tokenizer implementation (compatibility workaround)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Forward trust_remote_code=True to Transformers loaders",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.llama_cpp_dir is None:
        raise SystemExit("Provide --llama-cpp-dir or set LLAMA_CPP_PATH to your llama.cpp checkout")
    if args.skip_k_quants and args.skip_awq:
        raise SystemExit("Both --skip-k-quants and --skip-awq were set; enable at least one quantization pass")

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="[%(levelname)s] %(message)s")

    model_dir = args.model_dir.resolve()
    output_dir = args.output_dir.resolve()
    llama_cpp_dir = args.llama_cpp_dir.resolve()

    base_dir = output_dir / "base"
    base_file = base_dir / f"{args.model_name}.{args.base_precision.upper()}.gguf"

    logging.info("Converting %s into %s", model_dir, base_file)
    convert_to_base_gguf(model_dir, llama_cpp_dir, base_file, args.model_name, args.base_precision, args.force)

    if not args.skip_k_quants:
        quantize_bin = find_quantize_binary(llama_cpp_dir)
        logging.info("Found quantize binary at %s", quantize_bin)
        quantize_variants(args.quant_types, quantize_bin, base_file, output_dir, args.model_name, args.force)
    else:
        logging.info("K-block quantization pass skipped by request")

    if not args.skip_awq:
        logging.info("Starting AWQ quantization pass")
        run_awq_quantization(model_dir, llama_cpp_dir, output_dir, args.model_name, args)
    else:
        logging.info("AWQ pass skipped by request")

    logging.info("Done. GGUF artifacts are in %s", output_dir)


if __name__ == "__main__":
    main()

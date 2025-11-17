#!/usr/bin/env python3
"""Convert the Gemma3 Method2 Model2 LoRA evaluation checkpoint into GGUF formats for Model3 inference.

This script merges the evaluation LoRA checkpoint with the base HF weights and then
leverages the llama.cpp toolchain to emit the standard GGUF quantization variants
inside `models/inference/gemma3_method2_model3/gguf` so downstream tooling can reuse the
existing method3 GGUF collection.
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

import torch

try:
    import transformers.activations as hf_activations

    if not hasattr(hf_activations, "PytorchGELUTanh"):
        class PytorchGELUTanh(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.gelu(x, approximate="tanh")

        hf_activations.PytorchGELUTanh = PytorchGELUTanh
except ImportError:
    hf_activations = None

try:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    raise SystemExit(
        "Install 'peft' and 'transformers' before running this script: pip install peft transformers"
    ) from exc

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASE_MODEL_DIR = (
    WORKSPACE_ROOT / "models" / "finetuned" / "gemma3_method2_model2_lora" / "checkpoint-1400"
)
DEFAULT_LORA_MODEL_DIR = (
    WORKSPACE_ROOT / "models" / "finetuned" / "gemma3_method2_model2_lora" / "checkpoint-1400"
)
DEFAULT_MERGED_MODEL_DIR = (
    WORKSPACE_ROOT / "models" / "merged" / "gemma3_method2_model2_lora"
)
DEFAULT_OUTPUT_DIR = (
    WORKSPACE_ROOT / "models" / "inference" / "gemma3_method2_model2_lora" / "gguf"
)
DEFAULT_MODEL_NAME = "gemma3_method2_model2.LORA"
DEFAULT_CALIBRATION_PATH = WORKSPACE_ROOT / "data" / "gemma3_train.jsonl"
DEFAULT_K_QUANTS = (
    # Only produce the variants requested for Model3 evaluation
    "Q2_K",
    "Q3_K_L",
    "Q3_K_M",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
)
DEFAULT_LLAMA_CPP_DIR = (
    Path(os.environ["LLAMA_CPP_PATH"]).expanduser()
    if "LLAMA_CPP_PATH" in os.environ
    else None
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def run_cmd(cmd: List[str], *, cwd: Path | None = None) -> None:
    """Run a shell command while logging what is executed."""
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def resolve_script(base_dir: Path, script_name: str) -> Path:
    """Locate the llama.cpp helper script (allow underscore/ hyphen variants)."""
    candidates = {
        script_name,
        script_name.replace("-", "_"),
    }
    for variant in candidates:
        for prefix in (base_dir, base_dir / "scripts"):
            candidate = prefix / variant
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"{script_name} not found under {base_dir}")


def find_quantize_binary(llama_cpp_dir: Path) -> Path:
    """Find the quantize executable inside llama.cpp."""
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
        "quantize binary not found in llama.cpp build; run: cmake -S . -B build && cmake --build build -j"
    )


def merge_lora_model(
    base_dir: Path,
    lora_dir: Path,
    merged_dir: Path,
    *,
    trust_remote_code: bool,
    use_slow_tokenizer: bool,
    force: bool,
) -> Path:
    """Merge the LoRA adapter into the base checkpoint and persist the merged copy."""
    if merged_dir.exists():
        if force:
            logging.info("Removing existing merged model at %s", merged_dir)
            shutil.rmtree(merged_dir)
        elif any(merged_dir.iterdir()):
            logging.info("Merged LoRA model already exists at %s; skipping merge", merged_dir)
            return merged_dir
    merged_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Loading base HF model from %s", base_dir)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    logging.info("Loading LoRA weights from %s", lora_dir)
    lora_model = PeftModel.from_pretrained(base_model, lora_dir)
    merged_model = lora_model.merge_and_unload()

    logging.info("Saving merged model to %s", merged_dir)
    merged_model.save_pretrained(merged_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        base_dir,
        trust_remote_code=trust_remote_code,
        use_fast=not use_slow_tokenizer,
    )
    tokenizer.save_pretrained(merged_dir)

    special_tokens_file = base_dir / "special_tokens_map.json"
    if special_tokens_file.exists():
        shutil.copy(special_tokens_file, merged_dir / special_tokens_file.name)

    return merged_dir


def convert_to_base_gguf(
    model_dir: Path,
    llama_cpp_dir: Path,
    out_file: Path,
    model_name: str,
    precision: str,
    force: bool,
) -> None:
    """Convert the merged HF checkpoint to base GGUF via llama.cpp."""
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
    logging.info("Converted merged model to base GGUF: %s", out_file)


def quantize_variants(
    quant_types: Iterable[str],
    quantize_bin: Path,
    base_gguf: Path,
    output_root: Path,
    model_name: str,
    force: bool,
) -> None:
    """Generate quantized variants (Q* K-blocks) from the base GGUF."""
    quant_types = list(quant_types)
    if not quant_types:
        logging.info("No K-block quantization types provided; skipping this step")
        return

    for qtype in quant_types:
        out_dir = output_root / qtype
        out_file = out_dir / f"{model_name}.{qtype}.gguf"
        if out_file.exists() and not force:
            logging.info("%s already exists at %s; skipping", qtype, out_file)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [str(quantize_bin), str(base_gguf), str(out_file), qtype]
        run_cmd(cmd)
        logging.info("Generated %s variant at %s", qtype, out_file)


def load_calibration_samples(calib_path: Path, limit: int) -> List[str]:
    """Read calibration samples from a JSONL corpus for AWQ."""
    samples: List[str] = []
    if not calib_path.exists():
        logging.warning("Calibration data not found at %s; AWQ may fail", calib_path)
        return samples

    with calib_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if len(samples) >= limit:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "messages" in record:
                texts = [msg.get("content", "") for msg in record.get("messages", [])]
                text = "\n\n".join(part.strip() for part in texts if part)
            elif "text" in record:
                text = record["text"]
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
    """Quantize to AWQ then convert to GGUF."""
    try:
        from autoawq import AutoAWQForCausalLM
    except ImportError as exc:
        raise SystemExit("Install autoawq to build AWQ variants: pip install autoawq") from exc

    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit("Install transformers (already required) before running AWQ quantization")

    out_dir = output_root / "AWQ"
    out_file = out_dir / f"{model_name}.AWQ.gguf"
    if out_file.exists() and not args.force:
        logging.info("AWQ GGUF already exists at %s; skipping", out_file)
        return

    calib_samples = load_calibration_samples(args.calib_path, args.calib_samples)
    if not calib_samples:
        raise SystemExit(
            f"No calibration samples loaded from {args.calib_path}. Provide representative JSONL."
        )

    logging.info("Loading tokenizer for AWQ from %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        trust_remote_code=args.trust_remote_code,
        use_fast=not args.force_slow_tokenizer,
    )

    logging.info("Loading AWQ model (this may take a bit of time)")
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
        "AWQ quantization: group=%d version=%s zero_point=%s",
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

    tmp_dir = output_root / "_awq_tmp"
    if tmp_dir.exists() and args.force:
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Saving AWQ artifacts to %s", tmp_dir)
    model.save_quantized(tmp_dir)
    tokenizer.save_pretrained(tmp_dir)

    convert_script = resolve_script(llama_cpp_dir, "convert-awq-to-gguf.py")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(convert_script),
        str(tmp_dir),
        "--outfile",
        str(out_file),
        "--model-name",
        model_name,
    ]
    logging.info("Converting AWQ checkpoint to GGUF")
    run_cmd(cmd)
    logging.info("AWQ GGUF ready at %s", out_file)

    if not args.keep_awq_artifacts:
        logging.info("Cleaning up temporary AWQ directory %s", tmp_dir)
        shutil.rmtree(tmp_dir)
    else:
        logging.info("Keeping AWQ artifacts at %s", tmp_dir)


def parse_args() -> argparse.Namespace:
    """Parse the CLI options for the conversion pipeline."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=DEFAULT_BASE_MODEL_DIR,
        help="Path to the HF base checkpoint (default: models/finetuned/gemma3_method2_model2/checkpoint-1400)",
    )
    parser.add_argument(
        "--lora-dir",
        type=Path,
        default=DEFAULT_LORA_MODEL_DIR,
        help="Evaluation checkpoint for the LoRA weights (default: models/finetuned/gemma3_method2_model2_lora/checkpoint-1400)",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=DEFAULT_MERGED_MODEL_DIR,
        help="Where to write the merged LoRA+base checkpoint (default: models/merged/../)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination for GGUF artifacts (default: models/inference/gemma3_method2_model3/gguf)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Name embedded into GGUF metadata (default: gemma3_method2_model2.LORA)",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP_DIR,
        help="Path to your llama.cpp checkout (or set LLAMA_CPP_PATH)",
    )
    parser.add_argument(
        "--base-precision",
        type=str,
        choices=["f32", "f16", "bf16"],
        default="f16",
        help="Precision for base GGUF (default: f16)",
    )
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=list(DEFAULT_K_QUANTS),
        help="Which K-block quantizations to emit (default: all supported types)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite merged checkpoint and GGUF files even if they exist",
    )
    parser.add_argument(
        "--skip-awq",
        action="store_true",
        help="Skip AWQ quantization (less time and dependencies)",
    )
    parser.add_argument(
        "--calib-path",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help="JSONL corpus for AWQ calibration (default: data/gemma3_train.jsonl)",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=128,
        help="Number of samples to use for AWQ calibration",
    )
    parser.add_argument(
        "--awq-group-size",
        type=int,
        default=128,
        help="Group size used by AWQ quantization",
    )
    parser.add_argument(
        "--awq-version",
        type=str,
        default="GEMM",
        help="AWQ backend version: GEMM or GEMV",
    )
    parser.add_argument(
        "--awq-calib-batch-size",
        type=int,
        default=16,
        help="Batch size used during AWQ calibration",
    )
    parser.add_argument(
        "--awq-calib-seq-len",
        type=int,
        default=1536,
        help="Sequence length for AWQ calibration",
    )
    parser.add_argument(
        "--awq-clip-scale",
        type=float,
        default=None,
        help="Optional AWQ clipping factor",
    )
    parser.add_argument(
        "--awq-disable-zero-point",
        action="store_true",
        help="Disable the zero-point optimization inside AWQ",
    )
    parser.add_argument(
        "--awq-cache-on-cpu",
        action="store_true",
        help="Cache AWQ calibration tensors on CPU",
    )
    parser.add_argument(
        "--keep-awq-artifacts",
        action="store_true",
        help="Keep the temporary AWQ checkpoint after GGUF conversion",
    )
    parser.add_argument(
        "--force-slow-tokenizer",
        action="store_true",
        help="Use the slow tokenizer implementation (for compatibility)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote model code when loading the checkpoint",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Adjust logging verbosity",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.getLogger().setLevel(log_level)

    if args.llama_cpp_dir is None:
        raise SystemExit(
            "Provide --llama-cpp-dir or set LLAMA_CPP_PATH so llama.cpp tools can be located."
        )

    base_model_dir = args.base_model_dir.resolve()
    lora_dir = args.lora_dir.resolve()
    merged_dir = args.merged_dir.resolve()
    output_dir = args.output_dir.resolve()
    llama_cpp_dir = args.llama_cpp_dir.resolve()

    if not base_model_dir.exists():
        raise SystemExit(f"Base checkpoint not found: {base_model_dir}")
    if not lora_dir.exists():
        raise SystemExit(f"LoRA weights not found: {lora_dir}")
    if not llama_cpp_dir.exists():
        raise SystemExit(f"llama.cpp directory not found: {llama_cpp_dir}")

    logging.info("=" * 80)
    logging.info("LoRA GGUF Conversion for Gemma3 Method2 Model2")
    logging.info("Base HF checkpoint: %s", base_model_dir)
    logging.info("LoRA adapters:      %s", lora_dir)
    logging.info("Merged model output: %s", merged_dir)
    logging.info("GGUF output:         %s", output_dir)
    logging.info("LLAMA_CPP path:      %s", llama_cpp_dir)
    logging.info("Quant types:         %s", ", ".join(args.quant_types))
    logging.info("Include AWQ:         %s", not args.skip_awq)
    logging.info("=" * 80)

    merged_model_dir = merge_lora_model(
        base_model_dir,
        lora_dir,
        merged_dir,
        trust_remote_code=args.trust_remote_code,
        use_slow_tokenizer=args.force_slow_tokenizer,
        force=args.force,
    )

    base_dir = output_dir / "base"
    precision = args.base_precision.upper()
    base_file = base_dir / f"{args.model_name}.{precision}.gguf"

    logging.info("[1/3] Converting merged HF checkpoint to base GGUF (precision=%s)", precision)
    convert_to_base_gguf(merged_model_dir, llama_cpp_dir, base_file, args.model_name, args.base_precision, args.force)

    logging.info("[2/3] Generating K-block variants")
    quantize_bin = find_quantize_binary(llama_cpp_dir)
    quantize_variants(args.quant_types, quantize_bin, base_file, output_dir, args.model_name, args.force)

    if args.skip_awq:
        logging.info("[3/3] AWQ quantization skipped")
    else:
        logging.info("[3/3] Running AWQ quantization")
        run_awq(merged_model_dir, llama_cpp_dir, output_dir, args.model_name, args)

    logging.info("Conversion complete. GGUF artifacts live under %s", output_dir)
    logging.info("Available variants:")
    for variant in sorted(output_dir.iterdir()):
        if not variant.is_dir() or variant.name == "_awq_tmp":
            continue
        for gguf in variant.glob("*.gguf"):
            size_mb = gguf.stat().st_size / (1024 ** 2)
            logging.info("  %-20s %6.1f MB %s", variant.name, size_mb, gguf.name)


if __name__ == "__main__":
    main()

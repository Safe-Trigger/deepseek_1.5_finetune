#!/usr/bin/env python3
"""Merge the Method 2 / Model 3 LoRA adapter into the base Gemma-3 weights and emit GGUF variants."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

# ---------------------------------------------------------------------------
# Compatibility shim: autoawq / transformers <-> Unsloth expect PytorchGELUTanh
# ---------------------------------------------------------------------------
if not hasattr(transformers.activations, "PytorchGELUTanh"):
    import torch.nn as nn

    class PytorchGELUTanh(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._gelu = nn.GELU(approximate="tanh")

        def forward(self, x):  # type: ignore[override]
            return self._gelu(x)

    transformers.activations.PytorchGELUTanh = PytorchGELUTanh  # type: ignore[attr-defined]


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
CONVERT_SCRIPT = WORKSPACE_ROOT / "method2_finetuning" / "model3" / "gemma3_method2" / "scripts" / "convert_to_gguf.py"
DEFAULT_BASE_MODEL = "google/gemma-3-1b-it"
DEFAULT_ADAPTER_PATH = WORKSPACE_ROOT / "models" / "finetuned" / "gemma3_method2_model3_lora" / "best_model"
DEFAULT_MERGED_DIR = WORKSPACE_ROOT / "models" / "merged" / "gemma3_method2_model3_lora"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "models" / "inference" / "gemma3_method2_model3_lora" / "gguf"
DEFAULT_MODEL_NAME = "gemma3_method2_model3_lora"
DEFAULT_CALIB_PATH = WORKSPACE_ROOT / "data" / "model3_train.jsonl"
DEFAULT_K_QUANTS = (
    "Q2_K",
    "Q3_K_L",
    "Q3_K_M",
    "Q4_K_M",
    "Q4_K_S",
    "Q5_K_M",
)
DEFAULT_LLAMA_CPP = (
    Path(os.environ["LLAMA_CPP_PATH"]).expanduser() if "LLAMA_CPP_PATH" in os.environ else None
)

dtype_map = {
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f32": torch.float32,
}


def run_cmd(cmd: List[str]) -> None:
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def prepare_dir(path: Path, force: bool) -> None:
    if path.exists() and force:
        logging.info("Removing existing directory: %s", path)
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def merge_lora_adapter(
    base_model: str,
    adapter_path: Path,
    merged_dir: Path,
    *,
    merge_dtype: str,
    trust_remote_code: bool,
    force: bool,
    use_slow_tokenizer: bool,
) -> Path:
    if merge_dtype not in dtype_map:
        raise ValueError(f"Unsupported merge dtype: {merge_dtype}")

    ready_flag = merged_dir / "config.json"
    if ready_flag.exists() and not force:
        logging.info("Merged model already exists at %s; skipping merge.", merged_dir)
        return merged_dir

    prepare_dir(merged_dir, force)

    torch_dtype = dtype_map[merge_dtype]
    device_map = "auto" if torch.cuda.is_available() else None

    logging.info("Loading base model %s (dtype=%s)", base_model, merge_dtype)
    base_model_ref = base_model if isinstance(base_model, str) else str(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_ref,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )

    logging.info("Loading LoRA adapter from %s", adapter_path)
    lora_model = PeftModel.from_pretrained(model, str(adapter_path))

    logging.info("Merging LoRA weights into base model (this may take a few minutes)...")
    merged_model = lora_model.merge_and_unload()

    logging.info("Saving merged checkpoint to %s", merged_dir)
    merged_model.save_pretrained(merged_dir)

    tokenizer_source = adapter_path if (adapter_path / "tokenizer_config.json").exists() else base_model_ref
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=trust_remote_code,
        use_fast=not use_slow_tokenizer,
    )
    tokenizer.save_pretrained(merged_dir)

    for extra in ("chat_template.jinja", "special_tokens_map.json", "tokenizer.model"):
        src = adapter_path / extra
        if src.exists():
            shutil.copy(src, merged_dir / src.name)

    del merged_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return merged_dir


def build_convert_command(args: argparse.Namespace) -> List[str]:
    cmd = [
        sys.executable,
        str(CONVERT_SCRIPT),
        "--model-dir",
        str(args.merged_dir),
        "--output-dir",
        str(args.output_dir),
        "--llama-cpp-dir",
        str(args.llama_cpp_dir),
        "--model-name",
        args.model_name,
        "--base-precision",
        args.base_precision,
        "--quant-types",
    ]
    cmd += list(args.quant_types)
    if args.force:
        cmd.append("--force")
    if args.skip_awq:
        cmd.append("--skip-awq")
    else:
        cmd += [
            "--calib-path",
            str(args.calib_path),
            "--calib-samples",
            str(args.calib_samples),
            "--awq-group-size",
            str(args.awq_group_size),
            "--awq-version",
            args.awq_version,
            "--awq-calib-batch-size",
            str(args.awq_calib_batch_size),
            "--awq-calib-seq-len",
            str(args.awq_calib_seq_len),
        ]
        if args.awq_clip_scale is not None:
            cmd += ["--awq-clip-scale", str(args.awq_clip_scale)]
        if args.awq_disable_zero_point:
            cmd.append("--awq-disable-zero-point")
        if args.awq_cache_on_cpu:
            cmd.append("--awq-cache-on-cpu")
        if args.keep_awq_artifacts:
            cmd.append("--keep-awq-artifacts")
    if args.force_slow_tokenizer:
        cmd.append("--force-slow-tokenizer")
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if args.log_level:
        cmd += ["--log-level", args.log_level]
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL, help="Base HF model name or path.")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=DEFAULT_ADAPTER_PATH,
        help=f"Path to LoRA adapter (default: {DEFAULT_ADAPTER_PATH})",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=DEFAULT_MERGED_DIR,
        help=f"Where to store merged HF checkpoint (default: {DEFAULT_MERGED_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination for GGUF artifacts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Model name embedded in GGUF.")
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP,
        help="Path to llama.cpp checkout (or set LLAMA_CPP_PATH).",
    )
    parser.add_argument(
        "--merge-dtype",
        choices=list(dtype_map.keys()),
        default="f16",
        help="Precision used while merging the adapter (default: f16)",
    )
    parser.add_argument(
        "--base-precision",
        choices=["f32", "f16", "bf16"],
        default="f16",
        help="Base GGUF precision before quantization (default: f16)",
    )
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=list(DEFAULT_K_QUANTS),
        help="Quantization variants to generate via llama.cpp",
    )
    parser.add_argument("--skip-awq", action="store_true", help="Skip AWQ quantization stage.")
    parser.add_argument("--calib-path", type=Path, default=DEFAULT_CALIB_PATH, help="Calibration JSONL for AWQ.")
    parser.add_argument("--calib-samples", type=int, default=128, help="Samples for AWQ calibration.")
    parser.add_argument("--awq-group-size", type=int, default=128, help="AWQ group size.")
    parser.add_argument("--awq-version", type=str, default="GEMM", help="AWQ backend version (GEMM/GEMV).")
    parser.add_argument("--awq-calib-batch-size", type=int, default=16, help="AWQ calibration batch size.")
    parser.add_argument("--awq-calib-seq-len", type=int, default=1536, help="AWQ calibration sequence length.")
    parser.add_argument(
        "--awq-clip-scale",
        type=float,
        default=None,
        help="Optional AWQ clipping factor (default: None)",
    )
    parser.add_argument("--awq-disable-zero-point", action="store_true", help="Disable AWQ zero-point optimization.")
    parser.add_argument("--awq-cache-on-cpu", action="store_true", help="Cache AWQ tensors on CPU.")
    parser.add_argument("--keep-awq-artifacts", action="store_true", help="Keep temporary AWQ checkpoint.")
    parser.add_argument("--force", action="store_true", help="Overwrite merged + GGUF artifacts if they exist.")
    parser.add_argument("--force-slow-tokenizer", action="store_true", help="Use slow tokenizer implementations.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Trust remote code when loading models.")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosity for this script and delegated converter.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="[%(levelname)s] %(message)s")

    if args.llama_cpp_dir is None:
        raise SystemExit("Provide --llama-cpp-dir or set LLAMA_CPP_PATH to the llama.cpp checkout.")

    if not args.adapter_path.exists():
        raise SystemExit(f"LoRA adapter not found: {args.adapter_path}")
    if not CONVERT_SCRIPT.exists():
        raise SystemExit(f"convert_to_gguf.py not found at {CONVERT_SCRIPT}")

    merged_dir = merge_lora_adapter(
        args.base_model,
        args.adapter_path,
        args.merged_dir,
        merge_dtype=args.merge_dtype,
        trust_remote_code=args.trust_remote_code,
        force=args.force,
        use_slow_tokenizer=args.force_slow_tokenizer,
    )

    convert_cmd = build_convert_command(args)
    logging.info("Merged model ready at %s", merged_dir)
    logging.info("Delegating to GGUF conversion script...")
    run_cmd(convert_cmd)


if __name__ == "__main__":
    main()

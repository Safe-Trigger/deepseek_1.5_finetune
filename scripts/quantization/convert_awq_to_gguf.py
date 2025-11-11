#!/usr/bin/env python3
"""Convert an AutoAWQ export into a GGUF checkpoint.

This utility mirrors the functionality of the historical llama.cpp
`convert-awq-to-gguf.py` helper that has since been removed upstream.
It takes the quantized AutoAWQ safetensors export, dequantizes the
weights back to floating point, materialises a temporary Hugging Face
checkpoint, and then invokes `convert-hf-to-gguf.py` from a local
llama.cpp checkout. The resulting GGUF can optionally be requantized
using any format supported by llama.cpp (e.g. Q4_0, Q4_K_M, …).

Example:

    python scripts/quantization/convert_awq_to_gguf.py \
        --awq-dir models/inference/deepseek-r1-1p5b-model1/gguf/AWQ \
        --llama-cpp-dir /opt/llama.cpp \
        --outfile models/inference/deepseek-r1-1p5b-model1/gguf/AWQ/deepseek-r1-1p5b-model1.AWQ.Q4_0.gguf \
        --model-name deepseek-r1-1p5b-model1 \
        --quantize q4_0

The script keeps the temporary decoded checkpoint by default (under
``<awq-dir>/_dequant_tmp``); pass ``--cleanup`` to remove it after
conversion.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file


AWQ_DEFAULT_BITS = 4
AWQ_REORDER = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.int64)


def run_cmd(cmd: Iterable[str], *, cwd: Optional[Path] = None) -> None:
    logging.info("Running command: %s", " ".join(cmd))
    subprocess.run(list(cmd), cwd=cwd, check=True)


def resolve_script(base_dir: Path, script_name: str) -> Path:
    """Locate a script inside (or next to) a llama.cpp checkout."""

    variants = {script_name, script_name.replace("-", "_")}
    candidates: list[Path] = []
    for variant in variants:
        candidates.extend(
            [
                base_dir / variant,
                base_dir / "scripts" / variant,
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not find {script_name} under {base_dir}")


def _prepare_indices(total: int, pack: int, device: torch.device) -> torch.Tensor:
    """Build the column reordering indices used by AWQ packing."""

    order = AWQ_REORDER.to(device)
    base = torch.arange(total, device=device, dtype=torch.int64).view(-1, pack)
    return base[:, order].reshape(-1)


def _dequantize_awq_linear(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor],
    *,
    w_bit: int,
) -> torch.Tensor:
    """Reconstruct a floating-point weight matrix from AWQ tensors.

    The tensors follow the layout produced by AutoAWQ ``save_quantized``
    when using the GEMM backend (the default for Qwen/Qwen2 models).
    """

    if qweight.dtype != torch.int32:
        raise ValueError("qweight must be int32")
    if qzeros is not None and qzeros.dtype != torch.int32:
        raise ValueError("qzeros must be int32 when provided")

    device = torch.device("cpu")
    qweight = qweight.to(device)
    scales = scales.to(device, torch.float32)
    if qzeros is not None:
        qzeros = qzeros.to(device)

    pack = 32 // w_bit
    in_features = qweight.shape[0]
    out_features = qweight.shape[1] * pack

    # Trim any padding introduced during export.
    scales = scales[:, :out_features]
    n_groups = scales.shape[0]
    if n_groups == 0:
        raise ValueError("scales has zero rows; cannot infer group size")
    if in_features % n_groups != 0:
        raise ValueError(
            f"Incompatible shapes: in_features={in_features}, n_groups={n_groups}"
        )
    group_size = in_features // n_groups

    shifts = torch.arange(0, 32, w_bit, device=device, dtype=torch.int32)

    # Unpack the quantised weights and reorder columns to undo AWQ's bit layout.
    unpacked = torch.bitwise_right_shift(qweight[:, :, None], shifts)
    unpacked = unpacked.view(qweight.shape[0], -1)
    weight_indices = _prepare_indices(unpacked.shape[1], pack, device)
    unpacked = torch.bitwise_and(
        unpacked[:, weight_indices], (1 << w_bit) - 1
    ).to(torch.float32)

    if qzeros is not None:
        zeros_unpacked = torch.bitwise_right_shift(qzeros[:, :, None], shifts)
        zeros_unpacked = zeros_unpacked.view(qzeros.shape[0], -1)
        zero_indices = _prepare_indices(zeros_unpacked.shape[1], pack, device)
        zeros_unpacked = torch.bitwise_and(
            zeros_unpacked[:, zero_indices], (1 << w_bit) - 1
        ).to(torch.float32)
        zeros_unpacked = zeros_unpacked[:, : unpacked.shape[1]]
        zeros = zeros_unpacked.repeat_interleave(group_size, dim=0)
    else:
        zeros = torch.zeros_like(unpacked)

    expanded_scales = scales.repeat_interleave(group_size, dim=0)
    if expanded_scales.shape != unpacked.shape:
        raise ValueError(
            "Expanded scales do not match unpacked weight shape "
            f"({expanded_scales.shape} vs {unpacked.shape})"
        )

    dequant = (unpacked - zeros) * expanded_scales

    # AWQ stores weights in transposed form (in_features x out_features).
    return dequant.t().contiguous()


def dequantize_awq_checkpoint(
    awq_weights: Path,
    *,
    dtype: torch.dtype,
    w_bit: int,
) -> Dict[str, torch.Tensor]:
    """Return a floating-point state dict reconstructed from AWQ tensors."""

    logging.info("Dequantising AWQ weights from %s", awq_weights)
    output: Dict[str, torch.Tensor] = {}

    with safe_open(str(awq_weights), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        seen: set[str] = set()

        for key in keys:
            if key in seen:
                continue
            if key.endswith(".qweight"):
                base = key[: -len(".qweight")]
                qweight = handle.get_tensor(key)
                scales_key = base + ".scales"
                if scales_key not in keys:
                    raise KeyError(f"Missing {scales_key} for {base}")
                scales = handle.get_tensor(scales_key)
                zeros_key = base + ".qzeros"
                qzeros = handle.get_tensor(zeros_key) if zeros_key in keys else None

                weight = _dequantize_awq_linear(
                    qweight,
                    scales,
                    qzeros,
                    w_bit=w_bit,
                )
                output[f"{base}.weight"] = weight.to(dtype)
                seen.update({key, scales_key})
                if zeros_key in keys:
                    seen.add(zeros_key)
            elif key.endswith(".scales") or key.endswith(".qzeros"):
                # handled alongside the corresponding qweight
                continue
            else:
                tensor = handle.get_tensor(key)
                output[key] = tensor.to(dtype if tensor.is_floating_point() else tensor.dtype)
                seen.add(key)

    return output


def materialise_float_checkpoint(
    awq_dir: Path,
    target_dir: Path,
    *,
    dtype: torch.dtype,
    w_bit: int,
) -> None:
    """Create a temporary HF checkpoint with dequantised weights."""

    target_dir.mkdir(parents=True, exist_ok=True)

    # Copy the tokenizer/config artefacts, dropping the AWQ metadata from config.
    config_path = awq_dir / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    config.pop("quantization_config", None)
    with (target_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    for filename in [
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ]:
        src = awq_dir / filename
        if src.exists():
            shutil.copy2(src, target_dir / filename)

    dequantized = dequantize_awq_checkpoint(
        awq_dir / "model.safetensors",
        dtype=dtype,
        w_bit=w_bit,
    )
    save_file(dequantized, str(target_dir / "model.safetensors"), metadata=None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--awq-dir", type=Path, required=True, help="Path to the AutoAWQ export directory")
    parser.add_argument("--llama-cpp-dir", type=Path, required=True, help="Path to a local llama.cpp checkout")
    parser.add_argument("--outfile", type=Path, required=True, help="Destination GGUF file")
    parser.add_argument("--model-name", type=str, default=None, help="Model name to embed in GGUF metadata")
    parser.add_argument("--outtype", type=str, default="f16", choices=["f32", "f16", "bf16"], help="Base precision for convert-hf-to-gguf")
    parser.add_argument("--quantize", type=str, default=None, help="Optional GGUF quantisation target (e.g. q4_0, q4_k_m)")
    parser.add_argument("--tmp-dir", type=Path, default=None, help="Directory for the intermediate dequantised checkpoint")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"], help="Floating-point dtype used for the temporary checkpoint")
    parser.add_argument("--cleanup", action="store_true", help="Delete the temporary checkpoint after conversion")
    parser.add_argument("--log-level", default="INFO", help="Logging level (e.g. INFO, DEBUG)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="[%(levelname)s] %(message)s")

    awq_dir = args.awq_dir.resolve()
    llama_cpp_dir = args.llama_cpp_dir.resolve()
    outfile = args.outfile.resolve()
    outfile.parent.mkdir(parents=True, exist_ok=True)

    model_name = args.model_name or awq_dir.parent.name

    tmp_root = args.tmp_dir.resolve() if args.tmp_dir else awq_dir / "_dequant_tmp"
    float_checkpoint = tmp_root / "hf_fp"

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    logging.info("Materialising temporary HF checkpoint in %s", float_checkpoint)
    if float_checkpoint.exists():
        shutil.rmtree(float_checkpoint)
    materialise_float_checkpoint(
        awq_dir,
        float_checkpoint,
        dtype=dtype,
        w_bit=AWQ_DEFAULT_BITS,
    )

    convert_script = resolve_script(llama_cpp_dir, "convert-hf-to-gguf.py")
    cmd = [
        sys.executable,
        str(convert_script),
        str(float_checkpoint),
        "--outfile",
        str(outfile),
        "--model-name",
        model_name,
        "--outtype",
        args.outtype.lower(),
    ]
    if args.quantize:
        cmd.extend(["--quantize", args.quantize.lower()])

    run_cmd(cmd)

    if args.cleanup:
        logging.info("Cleaning up %s", tmp_root)
        shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        logging.info("Temporary checkpoint kept at %s", float_checkpoint)

    logging.info("Finished writing %s", outfile)


if __name__ == "__main__":
    main()
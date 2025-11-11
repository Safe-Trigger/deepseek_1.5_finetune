#!/usr/bin/env python3
"""
Export minimal files required for inference from a finetuned model directory
to a separate destination directory.

Required files typically include:
- config.json
- generation_config.json (optional but nice to have)
- model.safetensors (or pytorch_model.bin)
- tokenizer.json
- tokenizer_config.json
- special_tokens_map.json (if present)
- chat_template.jinja (if present)

Usage:
    python scripts/inference/export_inference_files.py \
    --src models/finetuned/deepseek-r1-1p5b-finetuned \
    --dst models/inference/deepseek-r1-1p5b-finetuned
"""

import argparse
import os
import shutil
from typing import List


WORKSPACE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
DEFAULT_SRC = os.path.join(
    WORKSPACE_ROOT, "models", "finetuned", "deepseek-r1-1p5b-finetuned"
)
DEFAULT_DST = os.path.join(
    WORKSPACE_ROOT, "models", "inference", "deepseek-r1-1p5b-finetuned"
)


ESSENTIALS: List[str] = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
]

OPTIONAL: List[str] = [
    "special_tokens_map.json",
    "chat_template.jinja",
]


def export_files(src: str, dst: str) -> None:
    if not os.path.isdir(src):
        raise FileNotFoundError(f"Source directory not found: {src}")
    os.makedirs(dst, exist_ok=True)

    # Resolve model weight filename
    weights_candidates = ["model.safetensors", "pytorch_model.bin"]
    found_weights = None
    for cand in weights_candidates:
        if os.path.exists(os.path.join(src, cand)):
            found_weights = cand
            break
    if found_weights and found_weights not in ESSENTIALS:
        # Ensure we copy the available weight file
        ESSENTIALS_WITH_WEIGHTS = [f for f in ESSENTIALS if f != "model.safetensors"]
        ESSENTIALS_WITH_WEIGHTS.append(found_weights)
    else:
        ESSENTIALS_WITH_WEIGHTS = ESSENTIALS

    to_copy = []
    for fname in ESSENTIALS_WITH_WEIGHTS + OPTIONAL:
        src_path = os.path.join(src, fname)
        if os.path.exists(src_path):
            to_copy.append(fname)

    if not to_copy:
        raise RuntimeError("No known inference files found in source directory.")

    for fname in to_copy:
        src_path = os.path.join(src, fname)
        dst_path = os.path.join(dst, fname)
        shutil.copy2(src_path, dst_path)
        print(f"Copied {fname}")

    # Write a small README
    readme_path = os.path.join(dst, "README_inference_files.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            """These are the minimal files required for Transformers to load the model for inference.\n\n
Point your loader at this folder, for example:\n\n
python scripts/inference/infer.py --model-path models/inference/deepseek-r1-1p5b-finetuned --prompt 'Hello' --stream\n"""
        )
    print(f"Wrote {os.path.relpath(readme_path, WORKSPACE_ROOT)}")


def parse_args():
    p = argparse.ArgumentParser(description="Export minimal inference files from a finetuned model directory")
    p.add_argument("--src", type=str, default=DEFAULT_SRC, help="Source finetuned model directory")
    p.add_argument("--dst", type=str, default=DEFAULT_DST, help="Destination directory to create/copy into")
    return p.parse_args()


def main():
    args = parse_args()
    export_files(args.src, args.dst)


if __name__ == "__main__":
    main()

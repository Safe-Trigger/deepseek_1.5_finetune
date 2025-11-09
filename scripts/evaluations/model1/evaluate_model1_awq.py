#!/usr/bin/env python3
"""Evaluate the Model 1 AWQ 4-bit checkpoint."""
from __future__ import annotations

from pathlib import Path

from .common import REPO_ROOT, run_variant

TEST_FILE = REPO_ROOT / "dataset" / "testing" / "testing_dataset.xlsx"
TOKENIZER_PATH = REPO_ROOT / "models" / "finetuned" / "deepseek-r1-1p5b-model1"
MODEL_PATH = (
    REPO_ROOT
    / "models"
    / "inference"
    / "deepseek-r1-1p5b-model1"
    / "gguf"
    / "AWQ"
)
OUTPUT_DIR = REPO_ROOT / "reports" / "model1_evaluation" / "awq"
VARIANT_NAME = "deepseek-r1-1p5b-model1.AWQ"


def main() -> None:
    args = [
        "--test-file",
        str(TEST_FILE),
        "--tokenizer-path",
        str(TOKENIZER_PATH),
        "--output-dir",
        str(OUTPUT_DIR),
        "--awq-model",
        f"{VARIANT_NAME}={MODEL_PATH}",
        "--disable-auto-discovery",
    ]
    run_variant(args)


if __name__ == "__main__":
    main()

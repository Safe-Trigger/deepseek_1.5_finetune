#!/usr/bin/env python3
"""Evaluate the finetuned Model 1 HF checkpoint only."""
from __future__ import annotations

from pathlib import Path

from .common import REPO_ROOT, run_variant

TEST_FILE = REPO_ROOT / "dataset" / "testing" / "testing_dataset.xlsx"
TOKENIZER_PATH = REPO_ROOT / "models" / "finetuned" / "deepseek-r1-1p5b-model1"
MODEL_PATH = TOKENIZER_PATH
OUTPUT_DIR = REPO_ROOT / "reports" / "model1_evaluation" / "hf"


def main() -> None:
    args = [
        "--test-file",
        str(TEST_FILE),
        "--tokenizer-path",
        str(TOKENIZER_PATH),
        "--output-dir",
        str(OUTPUT_DIR),
        "--hf-model",
        f"deepseek-r1-1p5b-model1={MODEL_PATH}",
        "--disable-auto-discovery",
    ]
    run_variant(args)


if __name__ == "__main__":
    main()

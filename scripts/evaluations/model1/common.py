#!/usr/bin/env python3
"""Shared helpers for Model 1 evaluation entrypoints."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_SCRIPT = REPO_ROOT / "scripts" / "evaluate_model1_variants.py"


def run_variant(extra_args: Sequence[str]) -> None:
    """Invoke the main evaluation script with preset and custom arguments."""
    spec = importlib.util.spec_from_file_location("evaluate_model1_variants", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load evaluation script at {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.main(list(extra_args))

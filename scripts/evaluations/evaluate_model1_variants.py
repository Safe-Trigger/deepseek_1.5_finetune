#!/usr/bin/env python3
"""Evaluate Model 1 variants on the held-out testing dataset.

The script scores multiple finetuned checkpoints (HF, GGUF, and AWQ) against the
classification task "Does this text require anonymization?" using Accuracy,
Precision, Recall, and F1. It exports metrics tables, latency/resource telemetry,
per-variant predictions, publication-ready visualisations, and a Markdown report.

Typical usage (after quantising models):

```
python scripts/evaluations/evaluate_model1_variants.py \
    --test-file dataset/testing/testing_dataset.xlsx \
    --tokenizer-path models/finetuned/deepseek-r1-1p5b-model1 \
    --hf-model deepseek-r1-1p5b-model1=models/finetuned/deepseek-r1-1p5b-model1 \
    --gguf-root models/inference/deepseek-r1-1p5b-model1/gguf \
    --output-dir reports/model1_evaluation
```

Prerequisites:
- Transformers + PyTorch installed (already in requirements.txt).
- `llama-cpp-python` installed if GGUF models are evaluated.
- `autoawq` installed if AWQ safetensor checkpoints are evaluated.
- `psutil` available for resource telemetry.
- The test workbook must include columns "Original" and "Need Anonymization".
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import psutil
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger("eval_model1_variants")

try:
    from llama_cpp import Llama  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    Llama = None

DEFAULT_TEST_FILE = Path("dataset/testing/testing_dataset.xlsx")
DEFAULT_TOKENIZER_PATH = Path("models/finetuned/deepseek-r1-1p5b-model1")
DEFAULT_OUTPUT_ROOT = Path("reports/model1_evaluation")
DEFAULT_HF_MODEL = Path("models/finetuned/deepseek-r1-1p5b-model1")
DEFAULT_GGUF_ROOT = Path("models/inference/deepseek-r1-1p5b-model1/gguf")
DEFAULT_AWQ_ROOT = DEFAULT_GGUF_ROOT / "AWQ"


@dataclass
class Sample:
    """Single evaluation item."""

    text: str
    label: str
    messages: List[Dict[str, str]]


@dataclass
class ModelVariant:
    """Descriptor for a model under test."""

    name: str
    path: Path
    kind: str  # "hf", "gguf", or "awq"


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(levelname)s: %(message)s")


LABEL_PATTERN = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def normalise_label(raw: str) -> str:
    cleaned = (raw or "").strip()
    match = LABEL_PATTERN.search(cleaned)
    if match:
        return "Yes" if match.group(1).lower() == "yes" else "No"
    lowered = cleaned.lower()
    if lowered.startswith("y"):
        return "Yes"
    if lowered.startswith("n"):
        return "No"
    LOGGER.warning("Unknown label '%s'; defaulting to 'No'", raw)
    return "No"


def build_messages(text: str) -> List[Dict[str, str]]:
    prompt = (
        "Does the following text require anonymization?\n\n"
        f"Text: {text.strip()}"
    )
    return [{"role": "user", "content": prompt}]


def load_samples(test_file: Path, limit: Optional[int] = None) -> List[Sample]:
    df = pd.read_excel(test_file)
    if "Original" not in df.columns or "Need Anonymization" not in df.columns:
        raise ValueError("Test workbook must contain 'Original' and 'Need Anonymization' columns.")
    samples: List[Sample] = []
    for _, row in df.iterrows():
        original = str(row["Original"]).strip()
        need = normalise_label(str(row["Need Anonymization"]))
        if not original:
            continue
        samples.append(Sample(text=original, label=need, messages=build_messages(original)))
    if limit is not None:
        samples = samples[:limit]
    return samples


def parse_model_arg(spec: str, kind: str) -> ModelVariant:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return ModelVariant(name=name.strip(), path=Path(path.strip()), kind=kind)
    path = Path(spec.strip())
    name = path.stem
    return ModelVariant(name=name, path=path, kind=kind)


def discover_gguf_models(root: Path) -> List[ModelVariant]:
    variants: List[ModelVariant] = []
    if not root.exists():
        return variants
    for gguf_path in sorted(root.glob("**/*.gguf")):
        name = gguf_path.stem
        variants.append(ModelVariant(name=name, path=gguf_path, kind="gguf"))
    return variants


def discover_awq_models(root: Path) -> List[ModelVariant]:
    variants: List[ModelVariant] = []
    if not root.exists():
        return variants
    if root.is_file():
        return variants
    for safetensor in sorted(root.glob("**/model.safetensors")):
        model_dir = safetensor.parent
        if model_dir.name.startswith("_"):
            continue
        if not (model_dir / "config.json").exists():
            continue
        parent_name = model_dir.parent.parent.name if model_dir.parent and model_dir.parent.parent else ""
        variant_name = f"{parent_name}.{model_dir.name}" if parent_name else model_dir.name
        variants.append(ModelVariant(name=variant_name, path=model_dir, kind="awq"))
    return variants


def ensure_exists(variant: ModelVariant) -> None:
    if not variant.path.exists():
        raise FileNotFoundError(f"Model path not found: {variant.path}")


def ensure_tokenizer(tokenizer_path: Path) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class LabelDecoder:
    """Convert raw generations into Yes/No labels with simple heuristics."""

    @staticmethod
    def decode(text: str) -> str:
        cleaned = (text or "").strip()
        match = LABEL_PATTERN.search(cleaned)
        if match:
            return "Yes" if match.group(1).lower() == "yes" else "No"
        lowered = cleaned.lower()
        if lowered.startswith("yes"):
            return "Yes"
        if lowered.startswith("no"):
            return "No"
        if "yes" in lowered and "no" not in lowered:
            return "Yes"
        if "no" in lowered and "yes" not in lowered:
            return "No"
        LOGGER.debug("Falling back to 'No' for ambiguous output: %s", cleaned)
        return "No"


class BaseEvaluator:
    def predict(self, sample: Sample) -> tuple[str, str]:  # returns (label, raw_text)
        raise NotImplementedError

    def close(self) -> None:
        return None


class HFEvaluator(BaseEvaluator):
    def __init__(
        self,
        model_path: Path,
        tokenizer: AutoTokenizer,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        device: Optional[str],
    ) -> None:
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        LOGGER.info("Loading HF model from %s", model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, sample: Sample) -> tuple[str, str]:
        prompt = self.tokenizer.apply_chat_template(
            sample.messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        do_sample = self.temperature > 0.0
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0, input_ids.shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        label = LabelDecoder.decode(text)
        return label, text


class GGUFPatchedLlama(BaseEvaluator):
    def __init__(
        self,
        model_path: Path,
        tokenizer: AutoTokenizer,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        n_ctx: int,
        n_threads: int,
        n_gpu_layers: int,
    ) -> None:
        if Llama is None:
            raise RuntimeError(
                "llama-cpp-python is required for GGUF evaluation. Install with `pip install llama-cpp-python`."
            )
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        LOGGER.info("Loading GGUF model from %s", model_path)
        try:
            self.llama = Llama(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers,
                logits_all=False,
                use_mlock=False,
                embedding=False,
            )
        except AssertionError as exc:
            raise RuntimeError(
                "llama-cpp failed to load the GGUF weights. Ensure the model file is intact and that "
                "your llama-cpp-python installation is built against a recent llama.cpp commit compatible with this GGUF."
            ) from exc
        stop = [s for s in {tokenizer.eos_token or "", "<|im_end|>", "</s>"} if s]
        self.stop_sequences = stop or None

    def predict(self, sample: Sample) -> tuple[str, str]:
        prompt = self.tokenizer.apply_chat_template(
            sample.messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        response = self.llama(
            prompt,
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stop=self.stop_sequences,
        )
        text = response["choices"][0]["text"].strip()
        label = LabelDecoder.decode(text)
        return label, text

    def close(self) -> None:
        # llama_cpp handles cleanup via GC; explicit close for symmetry.
        del self.llama


class AWQEvaluator(BaseEvaluator):
    def __init__(
        self,
        model_path: Path,
        tokenizer: AutoTokenizer,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        device: Optional[str],
    ) -> None:
        try:
            from autoawq import AutoAWQForCausalLM  # type: ignore
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "autoawq is required to evaluate AWQ checkpoints. Install via `pip install autoawq`."
            ) from exc

        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        LOGGER.info("Loading AWQ model from %s", model_path)
        self.model = AutoAWQForCausalLM.from_quantized(
            str(model_path),
            fuse_layers=True,
            trust_remote_code=True,
            device_map=target_device,
        )
        self.model.eval()
        # AutoAWQ wraps the underlying torch model under .model; fall back gracefully if layout differs.
        try:
            self.device = next(self.model.model.parameters()).device
        except AttributeError:
            try:
                self.device = next(self.model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def predict(self, sample: Sample) -> tuple[str, str]:
        prompt = self.tokenizer.apply_chat_template(
            sample.messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        do_sample = self.temperature > 0.0
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output_ids[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        label = LabelDecoder.decode(text)
        return label, text

    def close(self) -> None:
        if hasattr(self.model, "model"):
            del self.model.model
        del self.model


def evaluate_variant(
    variant: ModelVariant,
    samples: Sequence[Sample],
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
) -> dict:
    evaluator: BaseEvaluator
    if variant.kind == "hf":
        evaluator = HFEvaluator(
            model_path=variant.path,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=args.device,
        )
    elif variant.kind == "gguf":
        evaluator = GGUFPatchedLlama(
            model_path=variant.path,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            n_ctx=args.context_length,
            n_threads=args.n_threads,
            n_gpu_layers=args.n_gpu_layers,
        )
    elif variant.kind == "awq":
        evaluator = AWQEvaluator(
            model_path=variant.path,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=args.device,
        )
    else:
        raise ValueError(f"Unsupported model kind '{variant.kind}'")

    predictions: List[str] = []
    raw_outputs: List[str] = []
    latencies: List[float] = []
    rss_samples: List[float] = []
    gpu_samples: List[float] = []
    process = psutil.Process(os.getpid())
    rss_peak = float(process.memory_info().rss)

    cuda_device = None
    if hasattr(evaluator, "device") and isinstance(getattr(evaluator, "device"), torch.device):
        device_obj = getattr(evaluator, "device")
        if device_obj.type == "cuda" and torch.cuda.is_available():
            cuda_device = device_obj
            with torch.cuda.device(cuda_device):
                torch.cuda.reset_peak_memory_stats()

    for sample in samples:
        if cuda_device is not None:
            torch.cuda.synchronize(cuda_device)
        start_time = time.perf_counter()
        pred_label, raw_text = evaluator.predict(sample)
        if cuda_device is not None:
            torch.cuda.synchronize(cuda_device)
        elapsed = time.perf_counter() - start_time
        predictions.append(pred_label)
        raw_outputs.append(raw_text)
        latencies.append(elapsed)
        rss_now = float(process.memory_info().rss)
        rss_samples.append(rss_now)
        rss_peak = max(rss_peak, rss_now)
        if cuda_device is not None:
            with torch.cuda.device(cuda_device):
                gpu_now = float(torch.cuda.memory_allocated())
            gpu_samples.append(gpu_now)
    evaluator.close()

    if cuda_device is not None:
        with torch.cuda.device(cuda_device):
            gpu_peak = float(torch.cuda.max_memory_allocated())
            torch.cuda.empty_cache()
    else:
        gpu_peak = 0.0

    lat_array = np.array(latencies, dtype=np.float64) if latencies else np.array([], dtype=np.float64)
    rss_array = np.array(rss_samples, dtype=np.float64) if rss_samples else np.array([], dtype=np.float64)
    gpu_array = np.array(gpu_samples, dtype=np.float64) if gpu_samples else np.array([], dtype=np.float64)

    telemetry = {
        "latency_avg": float(lat_array.mean()) if latencies else 0.0,
        "latency_p95": float(np.percentile(lat_array, 95)) if latencies else 0.0,
        "latency_std": float(lat_array.std(ddof=0)) if latencies else 0.0,
        "rss_peak": rss_peak,
        "rss_avg": float(rss_array.mean()) if rss_samples else 0.0,
        "gpu_peak": gpu_peak,
        "gpu_avg": float(gpu_array.mean()) if gpu_samples else 0.0,
    }

    y_true = [sample.label for sample in samples]
    accuracy = accuracy_score(y_true, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        average="binary",
        pos_label="Yes",
        zero_division=0,
    )

    return {
        "variant": variant,
        "predictions": predictions,
        "raw_outputs": raw_outputs,
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": len(samples),
        },
        "telemetry": telemetry,
    }


def select_variants(args: argparse.Namespace) -> List[ModelVariant]:
    variants: List[ModelVariant] = []
    for spec in args.hf_model:
        variant = parse_model_arg(spec, "hf")
        ensure_exists(variant)
        variants.append(variant)
    if not variants and not args.disable_auto_discovery and DEFAULT_HF_MODEL.exists():
        variants.append(ModelVariant(name=DEFAULT_HF_MODEL.stem, path=DEFAULT_HF_MODEL, kind="hf"))

    for spec in args.gguf_model:
        variant = parse_model_arg(spec, "gguf")
        ensure_exists(variant)
        variants.append(variant)

    if args.gguf_root:
        variants.extend(discover_gguf_models(args.gguf_root))
    elif not args.disable_auto_discovery and not args.gguf_model and DEFAULT_GGUF_ROOT.exists():
        variants.extend(discover_gguf_models(DEFAULT_GGUF_ROOT))

    for spec in args.awq_model:
        variant = parse_model_arg(spec, "awq")
        ensure_exists(variant)
        variants.append(variant)

    if args.awq_root:
        variants.extend(discover_awq_models(args.awq_root))
    elif not args.disable_auto_discovery and not args.awq_model and DEFAULT_AWQ_ROOT.exists():
        variants.extend(discover_awq_models(DEFAULT_AWQ_ROOT))

    unique: Dict[str, ModelVariant] = {}
    for variant in variants:
        key = f"{variant.kind}:{variant.path.resolve()}"
        if key not in unique:
            unique[key] = variant
    return list(unique.values())


def format_metrics_table(metrics_rows: List[dict]) -> pd.DataFrame:
    records = []
    for row in metrics_rows:
        metrics = row["metrics"]
        telemetry = row.get("telemetry", {})
        records.append(
            {
                "Model": row["variant"].name,
                "Type": row["variant"].kind,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "Support": metrics["support"],
                "Latency Avg (ms)": telemetry.get("latency_avg", 0.0) * 1000.0,
                "Latency P95 (ms)": telemetry.get("latency_p95", 0.0) * 1000.0,
                "Latency Std (ms)": telemetry.get("latency_std", 0.0) * 1000.0,
                "RSS Avg (MiB)": telemetry.get("rss_avg", 0.0) / (1024.0 ** 2),
                "RSS Peak (MiB)": telemetry.get("rss_peak", 0.0) / (1024.0 ** 2),
                "GPU Avg (MiB)": telemetry.get("gpu_avg", 0.0) / (1024.0 ** 2),
                "GPU Peak (MiB)": telemetry.get("gpu_peak", 0.0) / (1024.0 ** 2),
            }
        )
    df = pd.DataFrame(records)
    df = df.sort_values(by="F1", ascending=False).reset_index(drop=True)
    return df


def ensure_output_dirs(root: Path, run_name: Optional[str]) -> Dict[str, Path]:
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / (run_name or timestamp)
    figures = run_dir / "figures"
    tables = run_dir / "tables"
    predictions = run_dir / "predictions"
    run_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(parents=True, exist_ok=True)
    return {"run": run_dir, "figures": figures, "tables": tables, "predictions": predictions}


def save_predictions(
    samples: Sequence[Sample],
    variant_result: dict,
    out_dir: Path,
) -> Path:
    variant = variant_result["variant"]
    rows = []
    for sample, pred, raw in zip(samples, variant_result["predictions"], variant_result["raw_outputs"]):
        rows.append(
            {
                "Original": sample.text,
                "GroundTruth": sample.label,
                "Predicted": pred,
                "RawOutput": raw,
            }
        )
    df = pd.DataFrame(rows)
    path = out_dir / f"{variant.name}_{variant.kind}_predictions.csv"
    df.to_csv(path, index=False)
    return path


def save_metrics_table(df: pd.DataFrame, out_dir: Path) -> Path:
    csv_path = out_dir / "metrics.csv"
    json_path = out_dir / "metrics.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)
    return csv_path


def plot_metrics(df: pd.DataFrame, out_dir: Path) -> Path:
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        plot_df = df.sort_values(by=metric)
        scores = plot_df[metric].values * 100.0
        if len(scores) == 0:
            ax.set_axis_off()
            continue
        y_pos = np.arange(len(plot_df))
        bars = ax.barh(y_pos, scores, color="#4C72B0")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(plot_df["Model"].values)
        ax.set_xlabel("%")
        ax.set_title(metric)
        ax.set_xlim(0, max(100.0, math.ceil(scores.max() / 5) * 5 if len(scores) else 100.0))
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2, f"{score:.1f}%", va="center", fontsize=9)
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    path = out_dir / "model1_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_latency(df: pd.DataFrame, out_dir: Path) -> Optional[Path]:
    if "Latency Avg (ms)" not in df.columns:
        return None
    if np.allclose(df["Latency Avg (ms)"].values, 0.0):
        return None
    plot_df = df.sort_values(by="Latency Avg (ms)")
    fig, ax = plt.subplots(figsize=(10, 6))
    xerr_values = None
    if "Latency Std (ms)" in plot_df.columns and not np.allclose(plot_df["Latency Std (ms)"].values, 0.0):
        xerr_values = plot_df["Latency Std (ms)"].values
    bars = ax.barh(
        plot_df["Model"],
        plot_df["Latency Avg (ms)"],
        xerr=xerr_values,
        color="#55A868",
        alpha=0.85,
    )
    ax.set_xlabel("Average Latency (ms)")
    ax.set_title("Average Per-Prompt Latency")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.6)
    for bar, lat in zip(bars, plot_df["Latency Avg (ms)"].values):
        ax.text(bar.get_width() + max(plot_df["Latency Avg (ms)"].max() * 0.02, 1.0), bar.get_y() + bar.get_height() / 2, f"{lat:.1f} ms", va="center", fontsize=9)
    plt.tight_layout()
    path = out_dir / "model1_latency.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_resource_usage(df: pd.DataFrame, out_dir: Path) -> Optional[Path]:
    if "RSS Peak (MiB)" not in df.columns:
        return None
    has_gpu = "GPU Peak (MiB)" in df.columns and not np.allclose(df["GPU Peak (MiB)"].values, 0.0)
    cols = 2 if has_gpu else 1
    fig, axes = plt.subplots(1, cols, figsize=(12, 5))
    if cols == 1:
        axes = np.array([axes])
    ax_cpu = axes[0]
    cpu_df = df.sort_values(by="RSS Peak (MiB)")
    cpu_bars = ax_cpu.barh(cpu_df["Model"], cpu_df["RSS Peak (MiB)"], color="#C44E52", alpha=0.85)
    ax_cpu.set_xlabel("Peak RSS (MiB)")
    ax_cpu.set_title("CPU Memory Usage")
    ax_cpu.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.6)
    for bar, val in zip(cpu_bars, cpu_df["RSS Peak (MiB)"].values):
        ax_cpu.text(bar.get_width() + max(cpu_df["RSS Peak (MiB)"].max() * 0.02, 1.0), bar.get_y() + bar.get_height() / 2, f"{val:.1f} MiB", va="center", fontsize=9)

    if has_gpu:
        ax_gpu = axes[1]
        gpu_df = df.sort_values(by="GPU Peak (MiB)")
        gpu_bars = ax_gpu.barh(gpu_df["Model"], gpu_df["GPU Peak (MiB)"], color="#8172B2", alpha=0.85)
        ax_gpu.set_xlabel("Peak GPU Memory (MiB)")
        ax_gpu.set_title("GPU Memory Usage")
        ax_gpu.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.6)
        for bar, val in zip(gpu_bars, gpu_df["GPU Peak (MiB)"].values):
            ax_gpu.text(bar.get_width() + max(gpu_df["GPU Peak (MiB)"].max() * 0.02, 1.0), bar.get_y() + bar.get_height() / 2, f"{val:.1f} MiB", va="center", fontsize=9)

    plt.tight_layout()
    path = out_dir / "model1_resource_usage.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(
    df_metrics: pd.DataFrame,
    samples: Sequence[Sample],
    figure_paths: Dict[str, Optional[Path]],
    out_dir: Path,
) -> Path:
    positives = sum(1 for sample in samples if sample.label == "Yes")
    negatives = len(samples) - positives
    best_row = df_metrics.iloc[0]

    latency_available = "Latency Avg (ms)" in df_metrics.columns and not np.allclose(df_metrics["Latency Avg (ms)"].values, 0.0)
    resource_available = "RSS Peak (MiB)" in df_metrics.columns and not np.allclose(df_metrics["RSS Peak (MiB)"].values, 0.0)

    fastest_line = "- Latency measurements were unavailable." if not latency_available else ""
    if latency_available:
        fastest_idx = df_metrics["Latency Avg (ms)"].idxmin()
        fastest_row = df_metrics.loc[fastest_idx]
        fastest_line = (
            f"- Fastest responses from **{fastest_row['Model']}**"
            f" ({fastest_row['Type']}) averaging {fastest_row['Latency Avg (ms)']:.1f} ms"
        )

    memory_line = "- Memory telemetry was unavailable."
    if resource_available:
        peak_idx = df_metrics["RSS Peak (MiB)"].idxmax()
        peak_row = df_metrics.loc[peak_idx]
        memory_line = (
            f"- Highest CPU footprint: **{peak_row['Model']}**"
            f" ({peak_row['RSS Peak (MiB)']:.1f} MiB RSS); GPU peak maxes at"
            f" {df_metrics['GPU Peak (MiB)'].max():.1f} MiB"
        )

    display_df = df_metrics.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1"]:
        if col in display_df:
            display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
    for col in ["Latency Avg (ms)", "Latency P95 (ms)", "Latency Std (ms)"]:
        if col in display_df:
            display_df[col] = display_df[col].map(lambda v: f"{v:.1f}")
    for col in ["RSS Avg (MiB)", "RSS Peak (MiB)", "GPU Avg (MiB)", "GPU Peak (MiB)"]:
        if col in display_df:
            display_df[col] = display_df[col].map(lambda v: f"{v:.1f}")

    visuals: List[str] = []
    metrics_fig = figure_paths.get("metrics")
    latency_fig = figure_paths.get("latency")
    resource_fig = figure_paths.get("resources")
    if metrics_fig is not None:
        visuals.append(f"![Evaluation Metrics]({metrics_fig.as_posix()})")
    if latency_fig is not None:
        visuals.append(f"![Per-Prompt Latency]({latency_fig.as_posix()})")
    if resource_fig is not None:
        visuals.append(f"![Resource Usage]({resource_fig.as_posix()})")

    lines = [
        "# Model 1 Evaluation Report",
        "",
        f"- **Test set size:** {len(samples)} examples",
        f"- **Positive (Needs Anonymization):** {positives}",
        f"- **Negative (Does Not Need):** {negatives}",
        "",
        "## Metrics",
        display_df.to_markdown(index=False),
        "",
        "## Highlights",
        (
            f"- Highest F1 achieved by **{best_row['Model']}**"
            f" ({best_row['Type']}) with F1={best_row['F1']:.4f}, Precision={best_row['Precision']:.4f},"
            f" Recall={best_row['Recall']:.4f}."
        ),
        "- Accuracy across models remains high, reflecting consistent binary predictions.",
        "- Precision and recall enable trade-off analysis between conservative vs. permissive anonymization flags.",
        "",
        "## Runtime Insights",
        fastest_line,
        memory_line,
        "",
        "## Visual Summary",
    ]

    if visuals:
        lines.extend(visuals + [""])
    else:
        lines.append("- Visual summaries unavailable.")
        lines.append("")

    lines.extend(
        [
            "## Methodology",
            "- Prompt template: `Does the following text require anonymization?` mirroring training data.",
            "- Metrics computed with sklearn (`pos_label='Yes'`).",
            "- GGUF models evaluated with `llama-cpp-python`; HF checkpoints via Transformers and AWQ via autoawq.",
            "",
            "## Reproduction",
            "Run `scripts/evaluations/evaluate_model1_variants.py --help` for invocation details.",
            "",
        ]
    )
    report_path = out_dir / "model1_evaluation_report.md"
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return report_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Model 1 variants on the testing dataset.")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="Path to the Excel testing dataset.")
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH, help="Path to load tokenizer/chat template from.")
    parser.add_argument("--hf-model", action="append", default=[], help="HF model spec (name=path or path).")
    parser.add_argument("--gguf-model", action="append", default=[], help="GGUF model spec (name=path or path).")
    parser.add_argument("--gguf-root", type=Path, default=None, help="Directory to recursively discover GGUF files.")
    parser.add_argument("--awq-model", action="append", default=[], help="AWQ model spec (name=dir or dir).")
    parser.add_argument("--awq-root", type=Path, default=None, help="Directory to recursively discover AWQ exports.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Directory to store reports.")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="Generation length for predictions.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p nucleus sampling value.")
    parser.add_argument("--max-examples", type=int, default=None, help="Optional cap on test examples (debug).")
    parser.add_argument("--run-name", type=str, default=None, help="Optional name for the evaluation run folder.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level (e.g. INFO, DEBUG).")
    parser.add_argument("--device", type=str, default=None, help="Device for HF models (e.g. cuda:0, cpu).")
    parser.add_argument("--context-length", type=int, default=2048, help="Context window for llama.cpp models.")
    parser.add_argument("--n-threads", type=int, default=os.cpu_count() or 4, help="CPU threads for llama.cpp models.")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="GPU layers for llama.cpp models.")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Skip failing variants instead of aborting the entire evaluation run.",
    )
    parser.add_argument(
        "--disable-auto-discovery",
        action="store_true",
        help="Do not automatically evaluate default checkpoints when none are specified.",
    )
    return parser.parse_args(args=argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    configure_logging(args.log_level)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    samples = load_samples(args.test_file, args.max_examples)
    if not samples:
        raise RuntimeError("No valid samples loaded from the testing dataset.")
    LOGGER.info("Loaded %s samples for evaluation", len(samples))

    tokenizer = ensure_tokenizer(args.tokenizer_path)

    variants = select_variants(args)
    if not variants:
        raise RuntimeError("No model variants provided. Use --hf-model/--gguf-model or ensure defaults exist.")
    LOGGER.info("Evaluating %d model variants", len(variants))

    output_dirs = ensure_output_dirs(args.output_dir, args.run_name)

    results: List[dict] = []
    failed_variants: List[str] = []
    for variant in variants:
        LOGGER.info("Evaluating variant %s (%s)", variant.name, variant.kind)
        try:
            result = evaluate_variant(variant, samples, tokenizer, args)
        except Exception as exc:  # pragma: no cover - defensive guard
            LOGGER.error("Evaluation failed for %s (%s): %s", variant.name, variant.kind, exc)
            failed_variants.append(f"{variant.name} ({variant.kind})")
            if not args.continue_on_error:
                raise
            LOGGER.info("Continuing to next variant because --continue-on-error was set")
            continue

        pred_path = save_predictions(samples, result, output_dirs["predictions"])
        LOGGER.info("Stored per-sample predictions for %s at %s", variant.name, pred_path)
        results.append(result)

    df_metrics = format_metrics_table(results)
    metrics_csv = save_metrics_table(df_metrics, output_dirs["tables"])
    metrics_fig = plot_metrics(df_metrics, output_dirs["figures"])
    latency_fig = plot_latency(df_metrics, output_dirs["figures"])
    resource_fig = plot_resource_usage(df_metrics, output_dirs["figures"])

    figure_refs: Dict[str, Optional[Path]] = {
        "metrics": metrics_fig.relative_to(output_dirs["run"]),
        "latency": latency_fig.relative_to(output_dirs["run"]) if latency_fig else None,
        "resources": resource_fig.relative_to(output_dirs["run"]) if resource_fig else None,
    }

    report_path = write_report(df_metrics, samples, figure_refs, output_dirs["run"])

    LOGGER.info("Metrics written to %s", metrics_csv)
    LOGGER.info("Metric figures saved to %s", metrics_fig)
    if latency_fig:
        LOGGER.info("Latency figure saved to %s", latency_fig)
    if resource_fig:
        LOGGER.info("Resource usage figure saved to %s", resource_fig)
    LOGGER.info("Report available at %s", report_path)

    if failed_variants:
        LOGGER.warning("%d variant(s) failed: %s", len(failed_variants), ", ".join(failed_variants))


if __name__ == "__main__":
    main()
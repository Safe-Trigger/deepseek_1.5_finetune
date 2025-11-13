#!/usr/bin/env python3
"""
Evaluation script for Gemma-3-1b-it fine-tuned model.
Computes metrics on validation set and generates sample predictions.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from gemma3_1b_finetuning.common.constants import GEMMA1B_SYSTEM_PROMPT

LOGGER = logging.getLogger("gemma1b_eval")


def configure_logging(level: str) -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    
    parser.add_argument("--model-path", type=Path, required=True,
                       help="Path to fine-tuned model")
    parser.add_argument("--test-file", type=Path, 
                       default="gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_val.jsonl",
                       help="Test/validation file")
    parser.add_argument("--output-file", type=Path,
                       default="results/gemma1b_evaluation.json",
                       help="Output file for results")
    parser.add_argument("--max-samples", type=int, default=100,
                       help="Maximum samples to evaluate")
    parser.add_argument("--max-new-tokens", type=int, default=512,
                       help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.1,
                       help="Generation temperature")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    
    return parser.parse_args()


def load_model_and_tokenizer(model_path: Path):
    """Load fine-tuned model and tokenizer."""
    LOGGER.info(f"Loading model from {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model.eval()
    return model, tokenizer


def generate_prediction(model, tokenizer, messages: List[Dict], 
                       max_new_tokens: int, temperature: float) -> str:
    """Generate prediction for a single sample."""
    # Apply chat template
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # Tokenize
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=1536
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0.0,
            top_p=0.9 if temperature > 0.0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode only the new tokens
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], 
        skip_special_tokens=True
    ).strip()
    
    return response


def compute_simple_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute simple string-based metrics."""
    metrics = {}
    
    # Exact match
    exact_matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    metrics["exact_match"] = exact_matches / len(predictions) if predictions else 0.0
    
    # Average prediction length
    avg_pred_len = np.mean([len(p.split()) for p in predictions]) if predictions else 0.0
    avg_ref_len = np.mean([len(r.split()) for r in references]) if references else 0.0
    
    metrics["avg_prediction_length"] = avg_pred_len
    metrics["avg_reference_length"] = avg_ref_len
    metrics["length_ratio"] = avg_pred_len / avg_ref_len if avg_ref_len > 0 else 0.0
    
    # Simple word overlap (approximates BLEU-1)
    total_overlap = 0
    total_pred_words = 0
    
    for pred, ref in zip(predictions, references):
        pred_words = set(pred.lower().split())
        ref_words = set(ref.lower().split())
        overlap = len(pred_words & ref_words)
        total_overlap += overlap
        total_pred_words += len(pred_words)
    
    metrics["word_overlap"] = total_overlap / total_pred_words if total_pred_words > 0 else 0.0
    
    return metrics


def evaluate_model(model, tokenizer, dataset, max_samples: int, 
                   max_new_tokens: int, temperature: float) -> Dict[str, Any]:
    """Evaluate model on dataset."""
    predictions = []
    references = []
    samples = []
    
    # Sample subset if needed
    eval_dataset = dataset.shuffle(seed=42).select(range(min(max_samples, len(dataset))))
    
    LOGGER.info(f"Evaluating on {len(eval_dataset)} samples...")
    
    for i, sample in enumerate(tqdm(eval_dataset, desc="Generating predictions")):
        try:
            messages = sample["messages"]
            
            # Generate prediction
            prediction = generate_prediction(
                model, tokenizer, messages[:-1],  # Exclude assistant response
                max_new_tokens, temperature
            )
            
            # Extract reference (assistant's response)
            reference = messages[-1]["content"]
            
            predictions.append(prediction)
            references.append(reference)
            
            # Store sample for analysis
            samples.append({
                "id": i,
                "user_prompt": messages[-2]["content"],  # User message
                "reference": reference,
                "prediction": prediction,
            })
            
        except Exception as e:
            LOGGER.error(f"Error processing sample {i}: {e}")
            continue
    
    # Compute metrics
    metrics = compute_simple_metrics(predictions, references)
    
    return {
        "metrics": metrics,
        "samples": samples[:10],  # Store first 10 for analysis
        "total_samples": len(predictions),
    }


def main():
    """Main evaluation function."""
    args = parse_args()
    configure_logging(args.log_level)
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    
    # Load test dataset
    LOGGER.info(f"Loading dataset from {args.test_file}")
    dataset = load_dataset("json", data_files=str(args.test_file))["train"]
    
    # Run evaluation
    results = evaluate_model(
        model, tokenizer, dataset, 
        args.max_samples, args.max_new_tokens, args.temperature
    )
    
    # Print results
    LOGGER.info("=" * 60)
    LOGGER.info("EVALUATION RESULTS")
    LOGGER.info("=" * 60)
    for metric, value in results["metrics"].items():
        LOGGER.info(f"{metric}: {value:.4f}")
    LOGGER.info(f"Total samples evaluated: {results['total_samples']}")
    
    # Print sample predictions
    LOGGER.info("\nSAMPLE PREDICTIONS:")
    LOGGER.info("=" * 60)
    for i, sample in enumerate(results["samples"][:3]):  # Show first 3
        LOGGER.info(f"Sample {i + 1}:")
        LOGGER.info(f"Input: {sample['user_prompt'][:100]}...")
        LOGGER.info(f"Reference: {sample['reference'][:100]}...")
        LOGGER.info(f"Prediction: {sample['prediction'][:100]}...")
        LOGGER.info("-" * 40)
    
    # Save results
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    LOGGER.info(f"Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
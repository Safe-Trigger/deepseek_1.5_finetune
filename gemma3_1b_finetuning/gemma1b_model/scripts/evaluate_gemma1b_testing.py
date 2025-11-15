#!/usr/bin/env python3
"""
Gemma-3-1b evaluation script for testing dataset.
Uses dataset/testing/testing_dataset.xlsx and saves results progressively to CSV.
"""

import argparse
import json
import logging
import pandas as pd
import re
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import numpy as np

# Evaluation metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from gemma3_1b_finetuning.common.constants import GEMMA1B_SYSTEM_PROMPT

LOGGER = logging.getLogger("gemma1b_test_eval")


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
                       help="Path to the fine-tuned Gemma model")
    parser.add_argument("--test-file", type=Path, 
                       default="dataset/testing/testing_dataset.xlsx",
                       help="Path to testing dataset Excel file")
    parser.add_argument("--output-dir", type=Path, 
                       default="reports/gemma1b_testing",
                       help="Directory to save evaluation results")
    parser.add_argument("--max-samples", type=int, default=None,
                       help="Maximum number of samples to evaluate (default: all)")
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for inference")
    parser.add_argument("--max-new-tokens", type=int, default=128,
                       help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0,
                       help="Sampling temperature (0.0 for greedy)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--save-frequency", type=int, default=10,
                       help="Save results every N samples")
    
    return parser.parse_args()


def load_model_and_tokenizer(model_path: Path) -> Tuple[Any, Any]:
    """Load the fine-tuned Gemma model and tokenizer."""
    LOGGER.info(f"Loading Gemma-1b model from {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    LOGGER.info(f"Model loaded successfully. Device: {model.device}")
    return model, tokenizer


def generate_prediction(model, tokenizer, original_text: str, improved_prompt: str, 
                       max_new_tokens: int = 128, temperature: float = 0.0) -> str:
    """Generate prediction using improved prompt."""
    
    # Create messages using improved prompt instead of system prompt
    messages = [
        {"role": "system", "content": improved_prompt},
        {"role": "user", "content": original_text}
    ]
    
    # Apply chat template
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # Tokenize
    inputs = tokenizer(
        prompt, 
        return_tensors="pt", 
        truncation=True, 
        max_length=1024,  # Reduced for faster processing
        padding=False
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        try:
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0.0,
                top_p=0.9 if temperature > 0.0 else None,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                num_beams=1,  # Greedy decoding for speed
            )
            
            # Decode only the new tokens
            response = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Remove "Anonymized:" prefix if present
            if response.lower().startswith('anonymized:'):
                response = response[len('anonymized:'):].strip()
            
            return response
        except Exception as e:
            LOGGER.error(f"Error during generation: {e}")
            return "[ERROR: Generation failed]"


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r'\s+', ' ', str(text).strip().lower())


def extract_need_prediction(original_text: str, prediction: str) -> str:
    """Extract need anonymization by comparing original vs prediction.
    
    If original and prediction are the same (or very similar), 
    the model decided no anonymization was needed -> 'No'
    If they are different, anonymization was applied -> 'Yes'
    """
    # Normalize texts for comparison
    original_norm = normalize_text(original_text)
    prediction_norm = normalize_text(prediction)
    
    # If texts are identical or very similar, no anonymization was done
    if original_norm == prediction_norm:
        return 'No'
    
    # Calculate similarity (simple character-based)
    if len(original_norm) > 0 and len(prediction_norm) > 0:
        # Simple similarity check - if >95% similar, consider as "no anonymization"
        similarity = len(set(original_norm.split()) & set(prediction_norm.split())) / max(len(set(original_norm.split())), len(set(prediction_norm.split())))
        if similarity > 0.95:
            return 'No'
    
    # If texts are different, anonymization was applied
    return 'Yes'


def save_progress_csv(df: pd.DataFrame, output_path: Path) -> None:
    """Save current progress to CSV file."""
    try:
        df.to_csv(output_path, index=False)
        LOGGER.info(f"✅ Progress saved: {len(df)} samples -> {output_path}")
    except Exception as e:
        LOGGER.error(f"❌ Error saving progress: {e}")


def evaluate_testing_dataset(model, tokenizer, test_df: pd.DataFrame, 
                           max_samples: int, output_dir: Path, 
                           save_frequency: int, **generation_kwargs) -> pd.DataFrame:
    """Evaluate model on testing dataset with progressive saving."""
    
    # Process in order (not random sampling)
    if max_samples and max_samples < len(test_df):
        eval_df = test_df.head(max_samples).reset_index(drop=True)
        LOGGER.info(f"Evaluating on first {max_samples} entries (in order)")
    else:
        eval_df = test_df.copy()
        LOGGER.info(f"Evaluating on all {len(eval_df)} entries (in order)")
    
    # Prepare results DataFrame
    results = []
    output_path = output_dir / "testing_results.csv"
    
    # Process each sample
    start_time = time.time()
    for idx, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc="Processing samples"):
        
        # Generate prediction using improved prompt
        prediction = generate_prediction(
            model, tokenizer, 
            row['Original'],
            row['Improved Prompt'], 
            **generation_kwargs
        )
        
        # Extract need classification by comparing original vs prediction
        pred_need = extract_need_prediction(row['Original'], prediction)
        
        # Store result with only required fields
        result = {
            'sample_id': idx,
            'original': row['Original'],
            'need_anonymization': row['Need Anonymization'],
            'improved_prompt': row['Improved Prompt'],
            'prediction': prediction,
            'pred_need_anonymization': pred_need,
            'timestamp': datetime.now().isoformat()
        }
        results.append(result)
        
        # Save progress periodically
        if (idx + 1) % save_frequency == 0 or idx == len(eval_df) - 1:
            results_df = pd.DataFrame(results)
            save_progress_csv(results_df, output_path)
            
            # Log progress
            elapsed = time.time() - start_time
            samples_per_sec = (idx + 1) / elapsed
            remaining_samples = len(eval_df) - (idx + 1)
            eta_seconds = remaining_samples / samples_per_sec if samples_per_sec > 0 else 0
            eta_mins = eta_seconds / 60
            
            LOGGER.info(f"📊 Progress: {idx + 1}/{len(eval_df)} | "
                       f"Speed: {samples_per_sec:.2f} samples/sec | "
                       f"ETA: {eta_mins:.1f} mins")
    
    return pd.DataFrame(results)


def compute_classification_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute classification metrics for need anonymization."""
    
    # Clean up predictions
    true_labels = df['need_anonymization'].str.strip()
    pred_labels = df['pred_need_anonymization'].str.strip()
    
    # Filter out unknown predictions for metric calculation
    valid_mask = pred_labels != 'Unknown'
    valid_true = true_labels[valid_mask]
    valid_pred = pred_labels[valid_mask]
    
    if len(valid_true) == 0:
        return {"error": "No valid predictions for metric computation"}
    
    # Compute metrics
    accuracy = accuracy_score(valid_true, valid_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        valid_true, valid_pred, average='weighted', zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(valid_true, valid_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'valid_predictions': len(valid_true),
        'total_predictions': len(df),
        'unknown_predictions': len(df) - len(valid_true),
        'confusion_matrix': cm.tolist()
    }


def compute_text_quality_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute BLEU and ROUGE metrics for text quality."""
    
    # Prepare references and candidates - use original as reference for comparison
    valid_mask = (df['original'].notna()) & (df['prediction'].notna())
    references = df[valid_mask]['original'].tolist()
    candidates = df[valid_mask]['prediction'].tolist()
    
    if not references or not candidates:
        return {"error": "No valid text pairs for quality metrics"}
    
    # BLEU Score
    try:
        # Tokenize references and candidates
        ref_tokens = [[ref.split()] for ref in references]
        cand_tokens = [cand.split() for cand in candidates]
        
        smoothie = SmoothingFunction().method4
        bleu_score = corpus_bleu(ref_tokens, cand_tokens, smoothing_function=smoothie)
    except Exception as e:
        LOGGER.warning(f"BLEU computation failed: {e}")
        bleu_score = 0.0
    
    # ROUGE Score
    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        rouge_scores = []
        
        for ref, cand in zip(references, candidates):
            scores = scorer.score(ref, cand)
            rouge_scores.append({
                'rouge1_f': scores['rouge1'].fmeasure,
                'rouge2_f': scores['rouge2'].fmeasure,
                'rougeL_f': scores['rougeL'].fmeasure
            })
        
        # Average scores
        avg_rouge1 = np.mean([s['rouge1_f'] for s in rouge_scores])
        avg_rouge2 = np.mean([s['rouge2_f'] for s in rouge_scores])
        avg_rougeL = np.mean([s['rougeL_f'] for s in rouge_scores])
        
    except Exception as e:
        LOGGER.warning(f"ROUGE computation failed: {e}")
        avg_rouge1 = avg_rouge2 = avg_rougeL = 0.0
    
    return {
        'bleu_score': bleu_score,
        'rouge1_f': avg_rouge1,
        'rouge2_f': avg_rouge2,
        'rougeL_f': avg_rougeL,
        'evaluated_samples': len(references)
    }


def main():
    """Main evaluation function."""
    args = parse_args()
    configure_logging(args.log_level)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    LOGGER.info("🔬 Gemma-1b Testing Dataset Evaluation")
    LOGGER.info("=" * 60)
    LOGGER.info(f"Model: {args.model_path}")
    LOGGER.info(f"Testing file: {args.test_file}")
    LOGGER.info(f"Output directory: {args.output_dir}")
    LOGGER.info(f"Save frequency: every {args.save_frequency} samples")
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    
    # Load testing dataset
    LOGGER.info(f"📁 Loading testing dataset from {args.test_file}")
    try:
        test_df = pd.read_excel(args.test_file)
        LOGGER.info(f"✅ Loaded {len(test_df)} test samples")
        LOGGER.info(f"Columns: {list(test_df.columns)}")
    except Exception as e:
        LOGGER.error(f"❌ Failed to load testing dataset: {e}")
        return
    
    # Run evaluation with progressive saving
    LOGGER.info("🚀 Starting evaluation with progressive CSV saving...")
    results_df = evaluate_testing_dataset(
        model, tokenizer, test_df,
        args.max_samples, args.output_dir, args.save_frequency,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature
    )
    
    # Final save
    final_csv_path = args.output_dir / "final_testing_results.csv"
    results_df.to_csv(final_csv_path, index=False)
    LOGGER.info(f"💾 Final results saved to: {final_csv_path}")
    
    # Compute and save metrics
    LOGGER.info("\n📊 Computing evaluation metrics...")
    
    # Classification metrics
    class_metrics = compute_classification_metrics(results_df)
    LOGGER.info("Need Anonymization Classification:")
    for key, value in class_metrics.items():
        if key != 'confusion_matrix':
            LOGGER.info(f"  {key}: {value}")
    
    # Text quality metrics
    quality_metrics = compute_text_quality_metrics(results_df)
    LOGGER.info("\nText Quality Metrics:")
    for key, value in quality_metrics.items():
        LOGGER.info(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    
    # Save all metrics
    all_metrics = {
        'classification': class_metrics,
        'text_quality': quality_metrics,
        'evaluation_info': {
            'total_samples': len(results_df),
            'model_path': str(args.model_path),
            'test_file': str(args.test_file),
            'timestamp': datetime.now().isoformat(),
            'generation_params': {
                'max_new_tokens': args.max_new_tokens,
                'temperature': args.temperature,
                'batch_size': args.batch_size
            }
        }
    }
    
    metrics_path = args.output_dir / "evaluation_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    LOGGER.info(f"📈 Metrics saved to: {metrics_path}")
    
    LOGGER.info("\n✅ Evaluation completed successfully!")
    LOGGER.info(f"📁 All results saved in: {args.output_dir}")


if __name__ == "__main__":
    main()
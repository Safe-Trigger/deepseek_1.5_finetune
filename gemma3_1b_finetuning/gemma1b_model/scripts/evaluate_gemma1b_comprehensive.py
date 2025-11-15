#!/usr/bin/env python3
"""
Comprehensive evaluation script for Gemma-3-1b-it fine-tuned model.
Based on Method 3 evaluation approach with full metrics computation.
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

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import numpy as np

# Evaluation metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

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
                       help="Path to fine-tuned Gemma-1b model")
    parser.add_argument("--test-file", type=Path, 
                       default="gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_val.jsonl",
                       help="Test/validation file")
    parser.add_argument("--output-dir", type=Path,
                       default="reports/gemma1b",
                       help="Output directory for results")
    parser.add_argument("--max-samples", type=int, default=500,
                       help="Maximum samples to evaluate")
    parser.add_argument("--max-new-tokens", type=int, default=512,
                       help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.1,
                       help="Generation temperature")
    parser.add_argument("--batch-size", type=int, default=4,
                       help="Inference batch size")
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    
    return parser.parse_args()


def load_model_and_tokenizer(model_path: Path):
    """Load fine-tuned model and tokenizer."""
    LOGGER.info(f"Loading Gemma-1b model from {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model.eval()
    LOGGER.info(f"Model loaded successfully. Device: {next(model.parameters()).device}")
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
        max_length=2048,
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
            )
            
            # Decode only the new tokens
            response = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            return response
        except Exception as e:
            LOGGER.error(f"Error during generation: {e}")
            return "[ERROR: Generation failed]"


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r'\s+', ' ', str(text).strip().lower())


def extract_user_content(messages: List[Dict]) -> str:
    """Extract the original text from user message."""
    for msg in messages:
        if msg["role"] == "user":
            content = msg["content"]
            # Extract original text after "Original:"
            if "Original:" in content:
                return content.split("Original:", 1)[1].strip()
            return content
    return ""


def extract_target_content(messages: List[Dict]) -> str:
    """Extract the target anonymized text from assistant message."""
    for msg in messages:
        if msg["role"] == "assistant":
            content = msg["content"]
            # Extract anonymized text after "Anonymized:"
            if "Anonymized:" in content:
                return content.split("Anonymized:", 1)[1].strip()
            return content
    return ""


def determine_need_anonymization(original: str, target: str) -> bool:
    """Determine if anonymization was needed based on original vs target."""
    original_norm = normalize_text(original)
    target_norm = normalize_text(target)
    return original_norm != target_norm


def determine_predicted_need(original: str, prediction: str) -> bool:
    """Determine if model predicted anonymization was needed."""
    original_norm = normalize_text(original)
    prediction_norm = normalize_text(prediction)
    return original_norm != prediction_norm


def extract_metadata_from_content(content: str) -> Dict[str, str]:
    """Extract metadata from the content (simplified)."""
    # For Gemma model, we'll infer area from content patterns
    content_lower = content.lower()
    
    if any(word in content_lower for word in ['medical', 'health', 'doctor', 'patient', 'diagnosis', 'hospital']):
        return {"area": "health"}
    elif any(word in content_lower for word in ['address', 'phone', 'email', 'location', 'street']):
        return {"area": "personal"}
    elif any(word in content_lower for word in ['bank', 'account', 'ssn', 'financial', 'credit', 'loan']):
        return {"area": "finance"}
    elif any(word in content_lower for word in ['work', 'job', 'company', 'employer', 'education', 'school']):
        return {"area": "career"}
    else:
        return {"area": "general"}


def evaluate_model_on_dataset(model, tokenizer, dataset, max_samples: int, 
                             max_new_tokens: int, temperature: float, batch_size: int) -> List[Dict]:
    """Evaluate model on dataset and return predictions with metadata."""
    
    # Sample subset if needed
    eval_dataset = dataset.shuffle(seed=42).select(range(min(max_samples, len(dataset))))
    
    LOGGER.info(f"Evaluating on {len(eval_dataset)} samples...")
    
    results = []
    
    # Process in batches (though we'll generate one by one for now)
    for i, sample in enumerate(tqdm(eval_dataset, desc="Generating predictions")):
        try:
            messages = sample["messages"]
            
            # Extract components
            original_text = extract_user_content(messages)
            target_text = extract_target_content(messages)
            
            # Generate prediction
            user_messages = [msg for msg in messages if msg["role"] != "assistant"]
            prediction = generate_prediction(
                model, tokenizer, user_messages, max_new_tokens, temperature
            )
            
            # Determine need for anonymization
            need_true = determine_need_anonymization(original_text, target_text)
            need_pred = determine_predicted_need(original_text, prediction)
            
            # Extract metadata
            metadata = extract_metadata_from_content(original_text)
            
            # Store result
            result = {
                "sample_id": i,
                "original_text": original_text,
                "target_text": target_text,
                "model_output": prediction,
                "processed_output": prediction,  # For Gemma, output is already processed
                "need_true": "Yes" if need_true else "No",
                "need_pred": "Yes" if need_pred else "No",
                "metadata_json": json.dumps(metadata),
                "area": metadata["area"]
            }
            
            results.append(result)
            
        except Exception as e:
            LOGGER.error(f"Error processing sample {i}: {e}")
            continue
    
    return results


def compute_need_anonymization_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute binary classification metrics for need anonymization prediction."""
    true_need = df['need_true'].str.strip().str.lower() == 'yes'
    pred_need = df['need_pred'].str.strip().str.lower() == 'yes'
    
    # Calculate metrics
    accuracy = accuracy_score(true_need, pred_need)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_need, pred_need, average='binary', zero_division=0
    )
    
    return {
        'need_accuracy': accuracy,
        'need_precision': precision,
        'need_recall': recall,
        'need_f1': f1,
        'total_samples': len(df)
    }


def compute_text_quality_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute text similarity metrics comparing processed output to target."""
    references = []
    hypotheses = []
    
    for _, row in df.iterrows():
        target = normalize_text(row['target_text'])
        processed = normalize_text(row['processed_output'])
        
        references.append([target.split()])
        hypotheses.append(processed.split())
    
    # BLEU Score
    smoothing = SmoothingFunction().method1
    try:
        bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothing)
    except Exception as e:
        LOGGER.error(f"Error computing BLEU: {e}")
        bleu_score = 0.0
    
    # ROUGE-L Score
    rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores = []
    
    for _, row in df.iterrows():
        try:
            target = normalize_text(row['target_text'])
            processed = normalize_text(row['processed_output'])
            score = rouge.score(target, processed)['rougeL'].fmeasure
            rouge_scores.append(score)
        except Exception as e:
            LOGGER.error(f"Error computing ROUGE for sample: {e}")
            rouge_scores.append(0.0)
    
    rouge_l = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0
    
    return {
        'bleu': bleu_score,
        'rouge_l': rouge_l
    }


def compute_bert_score(df: pd.DataFrame) -> Dict[str, float]:
    """Compute BERTScore if available."""
    try:
        from bert_score import score as bert_score_fn
        
        targets = [normalize_text(row['target_text']) for _, row in df.iterrows()]
        predictions = [normalize_text(row['processed_output']) for _, row in df.iterrows()]
        
        LOGGER.info("Computing BERTScore...")
        P, R, F1 = bert_score_fn(predictions, targets, lang='en', verbose=False)
        
        return {
            'bert_precision': float(P.mean()),
            'bert_recall': float(R.mean()),
            'bert_f1': float(F1.mean())
        }
    except ImportError:
        LOGGER.warning("BERTScore not available, skipping...")
        return {
            'bert_precision': None,
            'bert_recall': None,
            'bert_f1': None
        }
    except Exception as e:
        LOGGER.error(f"Error computing BERTScore: {e}")
        return {
            'bert_precision': None,
            'bert_recall': None,
            'bert_f1': None
        }


def analyze_performance_by_category(df: pd.DataFrame) -> Dict[str, Dict]:
    """Analyze performance breakdown by area and need label."""
    results = {}
    
    # By area
    for area in df['area'].unique():
        if pd.isna(area):
            continue
        area_df = df[df['area'] == area]
        need_metrics = compute_need_anonymization_metrics(area_df)
        text_metrics = compute_text_quality_metrics(area_df)
        results[f'area_{area}'] = {
            'samples': len(area_df),
            'accuracy': need_metrics['need_accuracy'],
            'f1': need_metrics['need_f1'],
            'bleu': text_metrics['bleu'],
            'rouge_l': text_metrics['rouge_l']
        }
    
    # By need label
    for need in df['need_true'].unique():
        if pd.isna(need):
            continue
        need_df = df[df['need_true'] == need]
        need_norm = need.strip().lower()
        
        # Calculate accuracy for this subset
        true_need = need_df['need_true'].str.strip().str.lower() == 'yes'
        pred_need = need_df['need_pred'].str.strip().str.lower() == 'yes'
        accuracy = accuracy_score(true_need, pred_need)
        
        results[f'need_{need_norm}'] = {
            'samples': len(need_df),
            'accuracy': accuracy
        }
    
    return results


def generate_detailed_report(df: pd.DataFrame, metrics: Dict, breakdown: Dict, 
                           output_dir: Path, model_path: str) -> None:
    """Generate detailed HTML evaluation report."""
    
    report_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Gemma-3-1b Evaluation Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
            .metric {{ background-color: #e8f4f8; padding: 10px; margin: 10px 0; border-radius: 3px; }}
            .sample {{ background-color: #f9f9f9; padding: 15px; margin: 10px 0; border-left: 4px solid #007acc; }}
            table {{ border-collapse: collapse; width: 100%; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f2f2f2; }}
            .good {{ color: #008000; font-weight: bold; }}
            .bad {{ color: #cc0000; font-weight: bold; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Gemma-3-1b Anonymization Model Evaluation</h1>
            <p><strong>Model Path:</strong> {model_path}</p>
            <p><strong>Evaluation Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Total Samples:</strong> {len(df)}</p>
        </div>
        
        <h2>Overall Metrics</h2>
        <div class="metric">
            <h3>Anonymization Need Classification</h3>
            <p>Accuracy: <span class="{'good' if metrics.get('need_accuracy', 0) > 0.8 else 'bad'}">{metrics.get('need_accuracy', 0):.4f}</span></p>
            <p>Precision: {metrics.get('need_precision', 0):.4f}</p>
            <p>Recall: {metrics.get('need_recall', 0):.4f}</p>
            <p>F1-Score: <span class="{'good' if metrics.get('need_f1', 0) > 0.8 else 'bad'}">{metrics.get('need_f1', 0):.4f}</span></p>
        </div>
        
        <div class="metric">
            <h3>Text Quality</h3>
            <p>BLEU Score: <span class="{'good' if metrics.get('bleu', 0) > 0.3 else 'bad'}">{metrics.get('bleu', 0):.4f}</span></p>
            <p>ROUGE-L: <span class="{'good' if metrics.get('rouge_l', 0) > 0.5 else 'bad'}">{metrics.get('rouge_l', 0):.4f}</span></p>
        </div>
        
        <div class="metric">
            <h3>Semantic Similarity (BERTScore)</h3>
            <p>Precision: {metrics.get('bert_precision', 'N/A')}</p>
            <p>Recall: {metrics.get('bert_recall', 'N/A')}</p>
            <p>F1: {metrics.get('bert_f1', 'N/A')}</p>
        </div>
        
        <h2>Performance by Category</h2>
        <table>
            <tr>
                <th>Category</th>
                <th>Samples</th>
                <th>Accuracy</th>
                <th>F1-Score</th>
                <th>BLEU</th>
                <th>ROUGE-L</th>
            </tr>
    """
    
    # Add category rows
    for category, stats in breakdown.items():
        if category.startswith('area_'):
            area = category.replace('area_', '')
            report_html += f"""
            <tr>
                <td>{area}</td>
                <td>{stats['samples']}</td>
                <td>{stats.get('accuracy', 0):.3f}</td>
                <td>{stats.get('f1', 0):.3f}</td>
                <td>{stats.get('bleu', 0):.3f}</td>
                <td>{stats.get('rouge_l', 0):.3f}</td>
            </tr>
            """
    
    report_html += """
        </table>
        
        <h2>Sample Predictions</h2>
    """
    
    # Add sample predictions
    for i in range(min(5, len(df))):
        row = df.iloc[i]
        need_correct = (row['need_true'].strip().lower() == row['need_pred'].strip().lower())
        report_html += f"""
        <div class="sample">
            <h4>Sample {i+1} - {'✓ Correct' if need_correct else '✗ Incorrect'}</h4>
            <p><strong>Area:</strong> {row['area']}</p>
            <p><strong>Need Anonymization:</strong> True: {row['need_true']}, Predicted: {row['need_pred']}</p>
            <p><strong>Original:</strong> {row['original_text'][:200]}...</p>
            <p><strong>Target:</strong> {row['target_text'][:200]}...</p>
            <p><strong>Prediction:</strong> {row['processed_output'][:200]}...</p>
        </div>
        """
    
    report_html += """
        </body>
    </html>
    """
    
    # Save report
    report_path = output_dir / "evaluation_report.html"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_html)
    
    LOGGER.info(f"Detailed report saved to: {report_path}")


def main():
    """Main evaluation function."""
    args = parse_args()
    configure_logging(args.log_level)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    LOGGER.info("🔍 Starting Gemma-3-1b Model Evaluation")
    LOGGER.info("=" * 60)
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    
    # Load test dataset
    LOGGER.info(f"Loading dataset from {args.test_file}")
    dataset = load_dataset("json", data_files=str(args.test_file))["train"]
    
    # Run evaluation
    LOGGER.info("Running model evaluation...")
    predictions = evaluate_model_on_dataset(
        model, tokenizer, dataset, 
        args.max_samples, args.max_new_tokens, args.temperature, args.batch_size
    )
    
    # Convert to DataFrame
    df = pd.DataFrame(predictions)
    
    # Save predictions
    predictions_path = args.output_dir / "predictions.csv"
    df.to_csv(predictions_path, index=False)
    LOGGER.info(f"Predictions saved to: {predictions_path}")
    
    LOGGER.info("\n" + "=" * 60)
    LOGGER.info("COMPUTING EVALUATION METRICS")
    LOGGER.info("=" * 60)
    
    # Compute main metrics
    LOGGER.info("\n1. Need Anonymization Classification Metrics:")
    need_metrics = compute_need_anonymization_metrics(df)
    for metric, value in need_metrics.items():
        if isinstance(value, float):
            LOGGER.info(f"  {metric}: {value:.4f}")
        else:
            LOGGER.info(f"  {metric}: {value}")
    
    LOGGER.info("\n2. Text Quality Metrics:")
    text_metrics = compute_text_quality_metrics(df)
    for metric, value in text_metrics.items():
        LOGGER.info(f"  {metric}: {value:.4f}")
    
    LOGGER.info("\n3. Semantic Similarity (BERTScore):")
    bert_metrics = compute_bert_score(df)
    for metric, value in bert_metrics.items():
        if value is not None:
            LOGGER.info(f"  {metric}: {value:.4f}")
        else:
            LOGGER.info(f"  {metric}: Not available")
    
    # Combine all metrics
    all_metrics = {**need_metrics, **text_metrics, **bert_metrics}
    
    # Save metrics
    metrics_path = args.output_dir / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    LOGGER.info(f"\n4. Metrics saved to: {metrics_path}")
    
    # Performance breakdown
    LOGGER.info("\n5. Performance Breakdown:")
    breakdown = analyze_performance_by_category(df)
    
    LOGGER.info("  By Area:")
    for category, stats in breakdown.items():
        if category.startswith('area_'):
            area = category.replace('area_', '')
            LOGGER.info(f"    {area}: {stats['samples']} samples, "
                      f"accuracy={stats['accuracy']:.3f}, f1={stats['f1']:.3f}, "
                      f"bleu={stats['bleu']:.3f}, rouge_l={stats['rouge_l']:.3f}")
    
    LOGGER.info("  By Need Label:")
    for category, stats in breakdown.items():
        if category.startswith('need_'):
            need = category.replace('need_', '')
            LOGGER.info(f"    {need}: {stats['samples']} samples, "
                      f"accuracy={stats['accuracy']:.3f}")
    
    # Generate detailed report
    generate_detailed_report(df, all_metrics, breakdown, args.output_dir, str(args.model_path))
    
    # Sample analysis
    LOGGER.info("\n6. Sample Analysis (First 3):")
    for i in range(min(3, len(df))):
        row = df.iloc[i]
        need_match = row['need_true'].strip().lower() == row['need_pred'].strip().lower()
        LOGGER.info(f"\n  Sample {i+1} ({'✓' if need_match else '✗'}):")
        LOGGER.info(f"    Need: True={row['need_true']}, Pred={row['need_pred']}")
        LOGGER.info(f"    Area: {row['area']}")
        LOGGER.info(f"    Original: {row['original_text'][:80]}...")
        LOGGER.info(f"    Target: {row['target_text'][:80]}...")
        LOGGER.info(f"    Prediction: {row['processed_output'][:80]}...")
    
    LOGGER.info("\n" + "=" * 60)
    LOGGER.info("🎉 GEMMA-1B EVALUATION COMPLETED")
    LOGGER.info("=" * 60)
    LOGGER.info(f"📁 Results saved to: {args.output_dir}")
    LOGGER.info(f"📊 Key Metrics:")
    LOGGER.info(f"  • Need Accuracy: {all_metrics.get('need_accuracy', 0):.3f}")
    LOGGER.info(f"  • Need F1: {all_metrics.get('need_f1', 0):.3f}")
    LOGGER.info(f"  • BLEU Score: {all_metrics.get('bleu', 0):.3f}")
    LOGGER.info(f"  • ROUGE-L: {all_metrics.get('rouge_l', 0):.3f}")


if __name__ == "__main__":
    main()
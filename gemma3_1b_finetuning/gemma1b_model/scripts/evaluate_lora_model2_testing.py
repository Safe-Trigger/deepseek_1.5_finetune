#!/usr/bin/env python3
"""
Evaluation script for Gemma3 Method2 Model2 LoRA fine-tuned model.
Uses the testing dataset (dataset/testing/testing_dataset.xlsx) to evaluate model performance on anonymization task.
Saves progressive evaluation results to an Excel file (.xlsx) and writes to it after every sample so
the file is updated immediately after each inference.
Adapted from evaluate_gemma1b_testing.py for LoRA model with appropriate prompting.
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
try:
    import transformers.activations as hf_activations
    import torch

    # Ensure compatibility: some packages (awq/autoawq) expect PytorchGELUTanh in transformers.activations
    if not hasattr(hf_activations, "PytorchGELUTanh"):
        class PytorchGELUTanh(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.gelu(x, approximate="tanh")

        hf_activations.PytorchGELUTanh = PytorchGELUTanh

    try:
        from peft import AutoPeftModelForCausalLM
    except Exception as e:  # pragma: no cover - friendly error handling
        raise SystemExit(
            "Failed to import 'peft'. This script requires PEFT and a recent version of Transformers that includes 'transformers.modeling_layers'.\n"
            "Please run: pip install -U peft transformers openpyxl\n"
            "If you're using a virtualenv, activate it first (e.g. source .venv/bin/activate).\n"
            "After upgrade, retry this script."
        )
except Exception as e:  # pragma: no cover - friendly error handling
    raise SystemExit(
        "Failed to import 'peft'. This script requires PEFT and a recent version of Transformers that includes 'transformers.modeling_layers'.\n"
        "Please run: pip install -U peft transformers openpyxl\n"
        "If you're using a virtualenv, activate it first (e.g. source .venv/bin/activate).\n"
        "After upgrade, retry this script."
    )
from transformers import AutoTokenizer
from tqdm import tqdm
import numpy as np

# Evaluation metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

LOGGER = logging.getLogger("lora_model2_test_eval")


def configure_logging(level: str) -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    
    parser.add_argument("--model-path", type=Path, 
                       default=Path("/home/pa-llm/pa-llm/deepseek_1.5_finetune/models/finetuned/gemma3_method2_model2_lora/checkpoint-1400"),
                       help="Path to the LoRA fine-tuned model (default: best checkpoint-1400)")
    parser.add_argument("--test-file", type=Path, 
                       default=Path("dataset/testing/testing_dataset.xlsx"),
                       help="Path to testing dataset Excel file")
    parser.add_argument("--output-dir", type=Path, 
                       default=Path("reports/lora_model2_testing"),
                       help="Directory to save evaluation results")
    parser.add_argument(
        "--max-samples",
        type=str,
        default=None,
        help="Maximum number of samples to evaluate (int), or use 'None'/'all' to evaluate all samples",
    )
    parser.add_argument("--batch-size", type=int, default=1,
                       help="Batch size for inference")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                       help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0,
                       help="Sampling temperature (0.0 for greedy, 0.1 for low randomness)")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda or cpu)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--save-frequency", type=int, default=10,
                       help="Save results every N samples")
    
    return parser.parse_args()


def load_lora_model_and_tokenizer(model_path: Path, device: str = "cuda") -> Tuple[Any, Any]:
    """Load the LoRA fine-tuned model and tokenizer."""
    LOGGER.info(f"Loading LoRA model from {model_path}")
    
    # Determine data type based on CUDA capabilities
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load LoRA model with PEFT
    model = AutoPeftModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True
    )
    
    model.eval()
    LOGGER.info(f"LoRA model loaded successfully. Device: {device}, Dtype: {torch_dtype}")
    return model, tokenizer


def format_chat_messages(messages: List[Dict[str, str]]) -> str:
    """
    Format messages according to Gemma3 chat template.
    According to the template, if first message is system, it gets combined with second user message:
    <start_of_turn>user\n{system_content} {user_content}<end_of_turn>\n
    Then any remaining messages follow the standard format.
    """
    formatted = ""
    
    # Check if first message is system
    if messages and messages[0]["role"] == "system":
        system_content = messages[0]["content"].strip()
        # Get second message (should be user)
        if len(messages) > 1 and messages[1]["role"] == "user":
            user_content = messages[1]["content"].strip()
            # Combine system and user message in one user turn
            formatted += f"<start_of_turn>user\n{system_content} {user_content}<end_of_turn>\n"
            # Process remaining messages starting from index 2
            messages = messages[2:]
        else:
            # If no second user message, just process system as normal
            messages = messages[1:]
    
    # Process remaining messages
    for message in messages:
        role = message["role"]
        content = message["content"].strip()
        
        if role == "user":
            formatted += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "assistant":
            formatted += f"<start_of_turn>model\n{content}<end_of_turn>\n"
    
    # Add model turn prefix for generation
    formatted += "<start_of_turn>model\n"
    
    return formatted


def generate_prediction(model, tokenizer, original_text: str, 
                       max_new_tokens: int = 1024, temperature: float = 0.1) -> str:
    """
    Generate anonymization prediction using appropriate prompt for the LoRA model.
    The model was trained with system prompt and messages format.
    System prompt from training: "You are an anonymization assistant. First detect whether the text 
    contains personally identifiable or sensitive information. If none is present, return the original 
    text unchanged. If PII is present, anonymize using only one or more of these techniques: 
    Generalization, Masking, Pseudonymization. Choose technique(s) based on context and privacy/utility 
    tradeoff; do not invent facts. Output ONLY the anonymized text, without any explanations or labels."
    """
    
    # System prompt used during training
    system_prompt = """You are an anonymization assistant. First detect whether the text contains personally identifiable or sensitive information. If none is present, return the original text unchanged. If PII is present, anonymize using only one or more of these techniques: Generalization, Masking, Pseudonymization. Choose technique(s) based on context and privacy/utility tradeoff; do not invent facts. Output ONLY the anonymized text, without any explanations or labels."""
    
    # User message with the text to anonymize
    user_message = original_text
    
    # Format messages for Gemma3 chat template
    # The chat template combines system and first user message into one user turn
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    
    # Format using Gemma3 chat template
    prompt = format_chat_messages(messages)
    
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
                top_p=0.95 if temperature > 0.0 else None,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                num_beams=1,
            )
            
            # Decode only the new tokens (skip the input prompt)
            response = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:], 
                skip_special_tokens=True
            ).strip()
            
            # Clean up response by removing special tokens
            response = response.replace("<end_of_turn>", "").strip()
            
            return response
            
        except Exception as e:
            LOGGER.error(f"Error during generation: {e}")
            return "[ERROR: Generation failed]"


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r'\s+', ' ', str(text).strip().lower())


def extract_need_prediction(original_text: str, response: str) -> str:
    """
    Extract the 'Need Anonymization' decision by comparing original text with model output.
    The model was trained to output ONLY the anonymized text without explanations or labels.
    If the output is the same as input (or very similar), no anonymization was needed -> 'No'
    If the output is different, anonymization was applied -> 'Yes'
    """
    
    if not response or response.startswith("[ERROR"):
        return "Error"
    
    # Normalize both texts for comparison
    original_norm = normalize_text(original_text)
    response_norm = normalize_text(response)
    
    # If texts are exactly the same, no anonymization was applied
    if original_norm == response_norm:
        return "No"
    
    # If response is empty or just whitespace
    if not response_norm:
        return "Unknown"
    
    # Calculate similarity using word overlap
    original_words = set(original_norm.split())
    response_words = set(response_norm.split())
    
    if original_words and response_words:
        # If >90% of words are the same, consider as "no anonymization needed"
        similarity = len(original_words & response_words) / max(len(original_words), len(response_words))
        if similarity > 0.90:
            return "No"
    
    # If texts are different, anonymization was applied
    return "Yes"


def save_progress_excel(df: pd.DataFrame, output_path: Path) -> None:
    """Save current progress to an Excel (.xlsx) file.

    We save the intermediate results after every sample to make sure the
    output file is updated immediately after inference.
    """
    try:
        # Use openpyxl which is listed in requirements.txt
        df.to_excel(output_path, index=False, engine="openpyxl")
        LOGGER.info(f"✅ Progress saved: {len(df)} samples -> {output_path}")
    except Exception as e:
        LOGGER.error(f"❌ Error saving progress to Excel: {e}")


def evaluate_testing_dataset(model, tokenizer, test_df: pd.DataFrame, 
                           max_samples: int, output_dir: Path, 
                           save_frequency: int, **generation_kwargs) -> pd.DataFrame:
    """Evaluate LoRA model on testing dataset with progressive saving."""
    
    # Process samples
    if max_samples and max_samples < len(test_df):
        eval_df = test_df.head(max_samples).reset_index(drop=True)
        LOGGER.info(f"Evaluating on first {max_samples} entries (in order)")
    else:
        eval_df = test_df.copy()
        LOGGER.info(f"Evaluating on all {len(eval_df)} entries (in order)")
    
    # Prepare results DataFrame
    results = []
    # Output path (Excel). We will save this file on every sample.
    output_path = output_dir / "lora_testing_results.xlsx"
    
    # Process each sample
    start_time = time.time()
    for idx, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc="Processing samples"):
        
        # Get original text
        original_text = row.get('Original', row.get('original', ''))
        need_anonymization = row.get('Need Anonymization', row.get('need_anonymization', ''))
        
        # Generate prediction
        prediction = generate_prediction(
            model, tokenizer, 
            original_text,
            **generation_kwargs
        )
        
        # Extract need classification by comparing original vs prediction
        pred_need = extract_need_prediction(original_text, prediction)
        
        # Store result
        result = {
            'sample_id': idx,
            'original_text': original_text[:100] if original_text else '',  # Truncate for CSV
            'improved_prompt': row.get('Improved Prompt', row.get('improved_prompt', '')),
            'need_anonymization_ground_truth': need_anonymization,
            'pred_need_anonymization': pred_need,
            'model_response': prediction[:200] if prediction else '',  # Truncate for CSV
            'full_model_response': prediction,  # Store full response separately
            'timestamp': datetime.now().isoformat()
        }
        results.append(result)
        
        # Save progress periodically
        # Save progress immediately after every sample — user requested Excel output
        # We keep the save_frequency to reduce repeated log spam but still write the file
        results_df = pd.DataFrame(results)
        # Save Excel directly to output_path (already .xlsx)
        save_progress_excel(results_df, output_path)

        # Log progress every save_frequency samples (but we still saved Excel every sample)
        if (idx + 1) % save_frequency == 0 or idx == len(eval_df) - 1:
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
    """Compute classification metrics for need anonymization decision."""
    
    # Clean up predictions
    true_labels = df['need_anonymization_ground_truth'].astype(str).str.strip()
    pred_labels = df['pred_need_anonymization'].astype(str).str.strip()
    
    # Filter out error predictions for metric calculation
    valid_mask = pred_labels != 'Error'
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
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'valid_predictions': int(len(valid_true)),
        'total_predictions': int(len(df)),
        'error_predictions': int(len(df) - len(valid_true)),
        'confusion_matrix': cm.tolist()
    }


def compute_text_quality_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute BLEU and ROUGE metrics for response quality."""
    
    # Prefer 'Improved Prompt' as the reference (ground-truth). If not present, fall back to original_text
    if 'improved_prompt' in df.columns:
        ref_col = 'improved_prompt'
    else:
        ref_col = 'original_text'

    # Use full responses for quality metrics
    valid_mask = (df[ref_col].notna()) & (df['full_model_response'].notna())
    references = df[valid_mask][ref_col].tolist()
    candidates = df[valid_mask]['full_model_response'].tolist()
    
    if not references or not candidates:
        return {"error": "No valid text pairs for quality metrics"}
    
    # BLEU Score
    try:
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
        
        avg_rouge1 = np.mean([s['rouge1_f'] for s in rouge_scores])
        avg_rouge2 = np.mean([s['rouge2_f'] for s in rouge_scores])
        avg_rougeL = np.mean([s['rougeL_f'] for s in rouge_scores])
        
    except Exception as e:
        LOGGER.warning(f"ROUGE computation failed: {e}")
        avg_rouge1 = avg_rouge2 = avg_rougeL = 0.0
    
    return {
        'bleu_score': float(bleu_score),
        'rouge1_f': float(avg_rouge1),
        'rouge2_f': float(avg_rouge2),
        'rougeL_f': float(avg_rougeL),
        'evaluated_samples': int(len(references))
    }


def main():
    """Main evaluation function."""
    args = parse_args()
    configure_logging(args.log_level)
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    LOGGER.info("🔬 LoRA Model2 Testing Dataset Evaluation")
    LOGGER.info("=" * 70)
    LOGGER.info(f"Model: {args.model_path}")
    LOGGER.info(f"Testing file: {args.test_file}")
    LOGGER.info(f"Output directory: {args.output_dir}")
    LOGGER.info(f"Save frequency: every {args.save_frequency} samples")
    LOGGER.info(f"Temperature: {args.temperature}")
    LOGGER.info(f"Max new tokens: {args.max_new_tokens}")
    
    # Load model and tokenizer
    try:
        model, tokenizer = load_lora_model_and_tokenizer(args.model_path, device=args.device)
    except Exception as e:
        LOGGER.error(f"❌ Failed to load model: {e}")
        return
    
    # Load testing dataset
    LOGGER.info(f"📁 Loading testing dataset from {args.test_file}")
    # Convert --max-samples if provided as string 'None' or 'all'
    if isinstance(args.max_samples, str) and args.max_samples.lower() in {"none", "all"}:
        args.max_samples = None
    elif isinstance(args.max_samples, str) and args.max_samples.isdigit():
        args.max_samples = int(args.max_samples)

    try:
        test_df = pd.read_excel(args.test_file)
        LOGGER.info(f"✅ Loaded {len(test_df)} test samples")
        LOGGER.info(f"Columns: {list(test_df.columns)}")
    except Exception as e:
        LOGGER.error(f"❌ Failed to load testing dataset: {e}")
        return
    
    # Run evaluation with progressive saving
    LOGGER.info("🚀 Starting evaluation with progressive Excel (.xlsx) saving...")
    results_df = evaluate_testing_dataset(
        model, tokenizer, test_df,
        args.max_samples, args.output_dir, args.save_frequency,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature
    )
    
    # Final save with truncated responses for readability
    final_xlsx_path = args.output_dir / "final_lora_testing_results.xlsx"
    # Save final Excel sheet with full results
    results_df.to_excel(final_xlsx_path, index=False, engine="openpyxl")
    LOGGER.info(f"💾 Final results saved to: {final_xlsx_path}")
    
    # Save full responses separately for detailed analysis
    full_responses_path = args.output_dir / "full_model_responses.jsonl"
    with open(full_responses_path, 'w') as f:
        for _, row in results_df.iterrows():
            f.write(json.dumps({
                'sample_id': row['sample_id'],
                'original_text': row['original_text'],
                'ground_truth': row['need_anonymization_ground_truth'],
                'improved_prompt': row.get('improved_prompt', ''),
                'prediction': row['pred_need_anonymization'],
                'full_response': row['full_model_response']
            }) + '\n')
    LOGGER.info(f"📝 Full responses saved to: {full_responses_path}")
    
    # Compute and save metrics
    LOGGER.info("\n📊 Computing evaluation metrics...")
    
    # Classification metrics
    class_metrics = compute_classification_metrics(results_df)
    LOGGER.info("\n🎯 Classification Metrics (Need Anonymization):")
    for key, value in class_metrics.items():
        if key != 'confusion_matrix':
            LOGGER.info(f"  {key}: {value}")
    
    # Text quality metrics
    quality_metrics = compute_text_quality_metrics(results_df)
    LOGGER.info("\n📈 Text Quality Metrics:")
    for key, value in quality_metrics.items():
        if isinstance(value, float):
            LOGGER.info(f"  {key}: {value:.4f}")
        else:
            LOGGER.info(f"  {key}: {value}")
    
    # Save all metrics
    all_metrics = {
        'classification': class_metrics,
        'text_quality': quality_metrics,
        'evaluation_info': {
            'total_samples': int(len(results_df)),
            'model_path': str(args.model_path),
            'test_file': str(args.test_file),
            'timestamp': datetime.now().isoformat(),
            'generation_params': {
                'max_new_tokens': args.max_new_tokens,
                'temperature': args.temperature,
                'device': args.device
            }
        }
    }
    
    metrics_path = args.output_dir / "evaluation_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    LOGGER.info(f"\n📋 Metrics saved to: {metrics_path}")
    
    LOGGER.info("\n" + "=" * 70)
    LOGGER.info("✅ Evaluation completed successfully!")
    LOGGER.info(f"📁 All results saved in: {args.output_dir}")
    LOGGER.info("=" * 70)


if __name__ == "__main__":
    main()

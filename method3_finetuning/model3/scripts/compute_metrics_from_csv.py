#!/usr/bin/env python3
"""
Compute evaluation metrics from the updated Method 3 predictions CSV.
Uses the corrected processed outputs that properly extract content after </think> tags.
"""

import pandas as pd
import json
import re
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    return re.sub(r'\s+', ' ', str(text).strip())

def compute_need_anonymization_metrics(df):
    """Compute binary classification metrics for need anonymization prediction."""
    # True labels: whether the ground truth says "Yes" to anonymization
    true_need = df['need_true'].str.strip().str.lower() == 'yes'
    
    # Predicted labels: whether the processed output differs from original text
    pred_need = []
    for _, row in df.iterrows():
        original_norm = normalize_text(row['original_text'])
        processed_norm = normalize_text(row['processed_output'])  # Use existing processed_output column
        pred_need.append(original_norm != processed_norm)
    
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

def compute_text_quality_metrics(df):
    """Compute text similarity metrics comparing processed output to target."""
    # Prepare texts for comparison
    references = []
    hypotheses = []
    
    for _, row in df.iterrows():
        target = normalize_text(row['target_text'])
        processed = normalize_text(row['processed_output'])  # Use existing processed_output column
        
        references.append([target.split()])
        hypotheses.append(processed.split())
    
    # BLEU Score
    smoothing = SmoothingFunction().method1
    bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smoothing)
    
    # ROUGE-L Score
    rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_scores = []
    
    for _, row in df.iterrows():
        target = normalize_text(row['target_text'])
        processed = normalize_text(row['processed_output'])  # Use existing processed_output column
        score = rouge.score(target, processed)['rougeL'].fmeasure
        rouge_scores.append(score)
    
    rouge_l = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0
    
    return {
        'bleu': bleu_score,
        'rouge_l': rouge_l
    }

def compute_bert_score(df):
    """Compute BERTScore if available."""
    try:
        from bert_score import score as bert_score_fn
        
        targets = [normalize_text(row['target_text']) for _, row in df.iterrows()]
        predictions = [normalize_text(row['processed_output']) for _, row in df.iterrows()]  # Use existing processed_output column
        
        P, R, F1 = bert_score_fn(predictions, targets, lang='en', verbose=False)
        
        return {
            'bert_precision': float(P.mean()),
            'bert_recall': float(R.mean()),
            'bert_f1': float(F1.mean())
        }
    except ImportError:
        print("BERTScore not available, skipping...")
        return {
            'bert_precision': None,
            'bert_recall': None,
            'bert_f1': None
        }

def analyze_performance_by_category(df):
    """Analyze performance breakdown by area and need label."""
    results = {}
    
    # By area
    for area in df['area'].unique():
        if pd.isna(area):
            continue
        area_df = df[df['area'] == area]
        need_metrics = compute_need_anonymization_metrics(area_df)
        results[f'area_{area}'] = {
            'samples': len(area_df),
            'accuracy': need_metrics['need_accuracy'],
            'f1': need_metrics['need_f1']
        }
    
    # By need label
    for need in df['need_true'].unique():
        if pd.isna(need):
            continue
        need_df = df[df['need_true'] == need]
        need_norm = need.strip().lower()
        
        # Calculate how many were correctly predicted
        correct_predictions = 0
        for _, row in need_df.iterrows():
            original_norm = normalize_text(row['original_text'])
            processed_norm = normalize_text(row['processed_output'])  # Use existing processed_output column
            predicted_need = original_norm != processed_norm
            actual_need = need_norm == 'yes'
            
            if predicted_need == actual_need:
                correct_predictions += 1
        
        results[f'need_{need_norm}'] = {
            'samples': len(need_df),
            'accuracy': correct_predictions / len(need_df) if len(need_df) > 0 else 0
        }
    
    return results

def main():
    """Main evaluation function."""
    # Load the updated predictions
    csv_path = Path("reports/method3/method3_model/predictions_reprocessed.csv")
    
    if not csv_path.exists():
        print(f"Predictions file not found: {csv_path}")
        print("Please run the post-processing script first.")
        return
    
    print("Loading updated predictions...")
    df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} predictions")
    print(f"Columns: {list(df.columns)}")
    
    # Parse metadata to get area information
    areas = []
    for _, row in df.iterrows():
        try:
            metadata = json.loads(row['metadata_json'])
            areas.append(metadata.get('area', 'unknown'))
        except:
            areas.append('unknown')
    
    df['area'] = areas
    
    print("\n" + "="*60)
    print("COMPUTING EVALUATION METRICS WITH CORRECTED PROCESSING")
    print("="*60)
    
    # Compute main metrics
    print("\n1. Need Anonymization Classification Metrics:")
    need_metrics = compute_need_anonymization_metrics(df)
    
    for metric, value in need_metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")
    
    print("\n2. Text Quality Metrics:")
    text_metrics = compute_text_quality_metrics(df)
    
    for metric, value in text_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n3. Semantic Similarity (BERTScore):")
    bert_metrics = compute_bert_score(df)
    
    for metric, value in bert_metrics.items():
        if value is not None:
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: Not available")
    
    # Combine all metrics
    all_metrics = {**need_metrics, **text_metrics, **bert_metrics}
    
    # Save updated metrics
    output_dir = Path("reports/method3/method3_model")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_path = output_dir / "metrics_corrected.json"
    with open(metrics_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"\n4. Metrics saved to: {metrics_path}")
    
    # Performance breakdown
    print("\n5. Performance Breakdown:")
    breakdown = analyze_performance_by_category(df)
    
    print("  By Area:")
    for category, stats in breakdown.items():
        if category.startswith('area_'):
            area = category.replace('area_', '')
            print(f"    {area}: {stats['samples']} samples, "
                  f"accuracy={stats['accuracy']:.3f}, f1={stats['f1']:.3f}")
    
    print("  By Need Label:")
    for category, stats in breakdown.items():
        if category.startswith('need_'):
            need = category.replace('need_', '')
            print(f"    {need}: {stats['samples']} samples, "
                  f"accuracy={stats['accuracy']:.3f}")
    
    # Sample comparison
    print("\n6. Sample Comparisons (First 3 rows):")
    for i in range(min(3, len(df))):
        row = df.iloc[i]
        print(f"\n  Sample {i+1}:")
        print(f"    Need True: {row['need_true']}")
        print(f"    Need Pred: {row['need_pred']}")
        print(f"    Original: {row['original_text'][:100]}...")
        print(f"    Target: {row['target_text'][:100]}...")
        print(f"    Raw Model Output: {str(row['model_output'])[:100]}...")
        print(f"    Processed Output: {row['processed_output'][:100]}...")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED")
    print("="*60)

if __name__ == "__main__":
    main()
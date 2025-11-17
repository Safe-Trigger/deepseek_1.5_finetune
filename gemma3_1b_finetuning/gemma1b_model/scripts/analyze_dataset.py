#!/usr/bin/env python3
"""
Dataset Analysis Script for Gemma-3-1b
Analyze text lengths and optimize sequence length settings.
"""

import utils.transport
import utils.session
import json
import statistics
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def load_and_analyze_dataset(file_path):
    """Load and analyze dataset for text lengths."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    
    return data

def analyze_text_lengths(data):
    """Analyze text lengths in the dataset."""
    user_lengths = []
    assistant_lengths = []
    total_lengths = []
    
    for sample in data:
        messages = sample["messages"]
        
        # Find user and assistant messages
        user_msg = None
        assistant_msg = None
        
        for msg in messages:
            if msg["role"] == "user":
                user_msg = msg["content"]
            elif msg["role"] == "assistant":
                assistant_msg = msg["content"]
        
        if user_msg and assistant_msg:
            user_len = len(user_msg.split())
            assistant_len = len(assistant_msg.split())
            total_len = user_len + assistant_len
            
            user_lengths.append(user_len)
            assistant_lengths.append(assistant_len)
            total_lengths.append(total_len)
    
    return user_lengths, assistant_lengths, total_lengths

def estimate_token_lengths(word_lengths, avg_tokens_per_word=1.3):
    """Estimate token lengths from word lengths."""
    return [int(length * avg_tokens_per_word) for length in word_lengths]

def print_length_stats(lengths, name):
    """Print statistics for length data."""
    print(f"\n{name} Statistics:")
    print(f"  Count: {len(lengths)}")
    print(f"  Mean: {statistics.mean(lengths):.1f}")
    print(f"  Median: {statistics.median(lengths):.1f}")
    print(f"  Std Dev: {statistics.stdev(lengths):.1f}")
    print(f"  Min: {min(lengths)}")
    print(f"  Max: {max(lengths)}")
    print(f"  25th percentile: {np.percentile(lengths, 25):.1f}")
    print(f"  75th percentile: {np.percentile(lengths, 75):.1f}")
    print(f"  95th percentile: {np.percentile(lengths, 95):.1f}")
    print(f"  99th percentile: {np.percentile(lengths, 99):.1f}")

def analyze_sample_content(data, num_samples=5):
    """Analyze sample content to understand text complexity."""
    print("\n" + "="*80)
    print("SAMPLE CONTENT ANALYSIS")
    print("="*80)
    
    # Sort by total length and show examples
    samples_with_length = []
    for sample in data:
        messages = sample["messages"]
        user_msg = ""
        assistant_msg = ""
        
        for msg in messages:
            if msg["role"] == "user":
                user_msg = msg["content"]
            elif msg["role"] == "assistant":
                assistant_msg = msg["content"]
        
        total_words = len(user_msg.split()) + len(assistant_msg.split())
        samples_with_length.append((total_words, user_msg, assistant_msg))
    
    samples_with_length.sort(key=lambda x: x[0], reverse=True)
    
    print(f"\nTOP {num_samples} LONGEST SAMPLES:")
    for i, (length, user, assistant) in enumerate(samples_with_length[:num_samples]):
        print(f"\n--- Sample {i+1} ({length} words) ---")
        print(f"User: {user[:200]}...")
        print(f"Assistant: {assistant[:200]}...")
        print(f"Estimated tokens: ~{int(length * 1.3)}")

def recommend_sequence_length(token_lengths):
    """Recommend optimal sequence length based on data analysis."""
    print("\n" + "="*80)
    print("SEQUENCE LENGTH RECOMMENDATIONS")
    print("="*80)
    
    percentiles = [80, 85, 90, 95, 99]
    
    print("\nCoverage Analysis:")
    for p in percentiles:
        length = int(np.percentile(token_lengths, p))
        print(f"  {p}% of samples fit in {length} tokens")
    
    # Memory considerations
    print("\nMemory vs Coverage Trade-offs:")
    configs = [
        (512, "Very Low Memory"),
        (768, "Low Memory"), 
        (1024, "Balanced"),
        (1536, "High Quality"),
        (2048, "Maximum Quality"),
        (2560, "Ultra Quality"),
    ]
    
    for seq_len, desc in configs:
        coverage = (np.array(token_lengths) <= seq_len).mean() * 100
        memory_estimate = seq_len * 4 * 1e-9 * 1000000000  # Rough estimate
        print(f"  {seq_len:4d} tokens: {coverage:5.1f}% coverage, ~{memory_estimate:.1f}GB memory, {desc}")
    
    # Recommendations
    print("\nRECOMMENDATIONS:")
    
    p95_length = int(np.percentile(token_lengths, 95))
    p90_length = int(np.percentile(token_lengths, 90))
    p85_length = int(np.percentile(token_lengths, 85))
    
    print(f"  🎯 OPTIMAL: {p95_length} tokens (covers 95% of data)")
    print(f"  ⚖️  BALANCED: {p90_length} tokens (covers 90% of data)")  
    print(f"  💾 MEMORY-SAFE: {p85_length} tokens (covers 85% of data)")
    
    return p95_length, p90_length, p85_length

def main():
    """Main analysis function."""
    print("📊 Gemma-3-1b Dataset Analysis")
    print("="*80)
    
    # File paths
    train_file = Path("gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_train.jsonl")
    val_file = Path("gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_val.jsonl")
    
    # Load datasets
    print(f"Loading training dataset: {train_file}")
    train_data = load_and_analyze_dataset(train_file)
    print(f"Loaded {len(train_data)} training samples")
    
    print(f"Loading validation dataset: {val_file}")
    val_data = load_and_analyze_dataset(val_file)
    print(f"Loaded {len(val_data)} validation samples")
    
    # Analyze lengths
    all_data = train_data + val_data
    user_lengths, assistant_lengths, total_lengths = analyze_text_lengths(all_data)
    
    # Convert to estimated token lengths
    user_token_lengths = estimate_token_lengths(user_lengths)
    assistant_token_lengths = estimate_token_lengths(assistant_lengths)
    total_token_lengths = estimate_token_lengths(total_lengths)
    
    # Print statistics
    print_length_stats(user_lengths, "User Message Words")
    print_length_stats(assistant_lengths, "Assistant Message Words")
    print_length_stats(total_lengths, "Total Message Words")
    
    print_length_stats(user_token_lengths, "User Message Tokens (Est.)")
    print_length_stats(assistant_token_lengths, "Assistant Message Tokens (Est.)")
    print_length_stats(total_token_lengths, "Total Message Tokens (Est.)")
    
    # Analyze sample content
    analyze_sample_content(all_data, num_samples=3)
    
    # Get recommendations
    optimal, balanced, safe = recommend_sequence_length(total_token_lengths)
    
    # Generate updated configurations
    print("\n" + "="*80)
    print("UPDATED TRAINING CONFIGURATIONS")
    print("="*80)
    
    print(f"""
📋 Based on dataset analysis, here are optimized configurations:

🎯 OPTIMAL QUALITY (95% coverage):
--max-seq-length {optimal}
--per-device-train-batch-size 2
--gradient-accumulation-steps 8
# Memory usage: ~15-18 GB

⚖️  BALANCED (90% coverage):  
--max-seq-length {balanced}
--per-device-train-batch-size 3
--gradient-accumulation-steps 6
# Memory usage: ~12-15 GB

💾 MEMORY-SAFE (85% coverage):
--max-seq-length {safe}
--per-device-train-batch-size 4
--gradient-accumulation-steps 4
# Memory usage: ~8-12 GB

🚀 RECOMMENDED FOR RTX 5090:
Use OPTIMAL configuration since your GPU has 31.4GB memory.
The longer sequences will preserve more context and improve quality.
    """)

if __name__ == "__main__":
    main()
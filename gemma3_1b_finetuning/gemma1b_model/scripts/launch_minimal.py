#!/usr/bin/env python3
"""
Memory-optimized launch script for Gemma-3-1b when GPU memory is limited.
Uses minimal memory settings for shared GPU environments.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(PROJECT_ROOT))


def check_gpu_memory():
    """Check available GPU memory."""
    try:
        import torch
        if torch.cuda.is_available():
            memory_free = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
            memory_free_gb = memory_free / (1024**3)
            print(f"Available GPU memory: {memory_free_gb:.1f} GB")
            return memory_free_gb
    except:
        pass
    return 0


def get_minimal_config() -> dict:
    """Get minimal memory configuration for shared GPU."""
    return {
        "num_train_epochs": 8.0,   # Fewer epochs but still effective
        "max_seq_length": 320,     # Optimal for 95% data coverage
        "per_device_train_batch_size": 4,  # Larger batch since sequences are shorter
        "per_device_eval_batch_size": 4,   
        "gradient_accumulation_steps": 4,  # Effective batch size = 16
        "learning_rate": 2e-5,     
        "eval_steps": 200,         
        "save_steps": 200,
        "logging_steps": 50,
        "early_stopping_patience": 2,
        "dataloader_num_workers": 2,  
        "run_name": "gemma1b-minimal-optimized",
    }


def main():
    """Launch minimal memory training."""
    print("🚀 Gemma-3-1b Minimal Memory Training")
    print("=" * 50)
    
    # Check GPU memory
    available_memory = check_gpu_memory()
    if available_memory < 8.0:  # Lowered threshold since sequences are shorter
        print(f"⚠️  Warning: Only {available_memory:.1f} GB GPU memory available")
        print("Consider waiting for other processes to finish")
        response = input("Continue anyway? [y/N]: ").strip().lower()
        if response not in ["y", "yes"]:
            print("❌ Training cancelled")
            return 1
    
    # Get minimal config
    config = get_minimal_config()
    
    # Build command
    script_path = Path(__file__).parent / "train_gemma1b.py"
    cmd = [sys.executable, str(script_path)]
    
    # Add minimal config
    for key, value in config.items():
        if key == "run_name":
            cmd.extend(["--run-name", value])
        else:
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    
    # Add memory optimizations
    cmd.extend([
        "--fp16",  # Use FP16 instead of BF16 for less memory
        "--gradient-checkpointing",
        "--dataloader-num-workers", "1",
        "--disable-wandb",  # Disable logging to save memory
    ])
    
    print("🔧 Minimal Memory Command:")
    print(" ".join(cmd))
    print()
    
    # Confirm execution
    response = input("Start minimal memory training? [Y/n]: ").strip().lower()
    if response and response not in ["y", "yes"]:
        print("❌ Training cancelled")
        return 0
    
    print("🎯 Starting minimal memory training...")
    print("=" * 50)
    
    # Execute training
    try:
        result = subprocess.run(cmd, check=True)
        print("🎉 Training completed successfully!")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return 1


if __name__ == "__main__":
    sys.exit(main())
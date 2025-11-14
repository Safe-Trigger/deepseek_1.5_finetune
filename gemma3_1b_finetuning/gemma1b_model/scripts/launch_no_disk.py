#!/usr/bin/env python3
"""
Disk-space optimized launch script for Gemma-3-1b when storage is limited.
Minimizes checkpoints, logging, and cache usage.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(PROJECT_ROOT))


def check_disk_space():
    """Check available disk space."""
    try:
        import shutil
        total, used, free = shutil.disk_usage("/")
        free_gb = free / (1024**3)
        used_percent = (used / total) * 100
        print(f"Disk usage: {used_percent:.1f}% ({free_gb:.1f} GB free)")
        return free_gb
    except Exception as e:
        print(f"Error checking disk space: {e}")
        return 0


def get_minimal_disk_config() -> dict:
    """Get minimal disk space configuration."""
    return {
        "num_train_epochs": 6.0,  # Fewer epochs to finish faster
        "max_seq_length": 320,     # Optimal for 95% data coverage
        "per_device_train_batch_size": 8,  # Large batch for efficiency
        "per_device_eval_batch_size": 8,   
        "gradient_accumulation_steps": 2,  # Effective batch size = 16
        "learning_rate": 2e-5,     
        "eval_steps": 5000,        # Very infrequent evaluation
        "save_steps": 50000,       # Save only at end (larger than total steps)
        "logging_steps": 100,
        "early_stopping_patience": 10,  # High patience to avoid early saves
        "dataloader_num_workers": 1,  
        "save_total_limit": 1,     # Keep only final checkpoint
        "run_name": "gemma1b-minimal-disk",
        "logging_dir": None,       # Disable tensorboard logs
        "report_to": [],           # Disable all reporting
    }


def main():
    """Launch minimal disk space training."""
    print("💾 Gemma-3-1b Minimal Disk Space Training")
    print("=" * 50)
    
    # Check disk space
    available_space = check_disk_space()
    if available_space < 2.0:
        print(f"❌ Error: Only {available_space:.1f} GB free space")
        print("Need at least 2GB for training. Please clean up disk space.")
        return 1
    elif available_space < 5.0:
        print(f"⚠️  Warning: Only {available_space:.1f} GB free space")
        print("Training with minimal disk usage settings...")
    
    # Get minimal config
    config = get_minimal_disk_config()
    
    # Set environment variables to minimize cache usage
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_cache"
    os.environ["TRANSFORMERS_CACHE"] = "/tmp/transformers_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
    
    # Build command
    script_path = Path(__file__).parent / "train_gemma1b.py"
    cmd = [sys.executable, str(script_path)]
    
    # Add minimal config
    for key, value in config.items():
        if key == "run_name":
            cmd.extend(["--run-name", value])
        elif key == "logging_dir" and value is None:
            continue  # Skip None values
        elif key == "report_to":
            continue  # Skip report_to, will handle separately
        else:
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    
    # Add space-saving optimizations
    cmd.extend([
        "--disable-wandb",  # No W&B logging
        "--fp16",  # Use FP16 to save memory and storage
        "--gradient-checkpointing",
        "--dataloader-num-workers", "1",
        "--prediction-loss-only",  # Minimal evaluation logging
        "--dataloader-pin-memory", "false",  # Save memory
    ])
    
    # Create minimal output directory
    output_dir = Path("models/gemma/gemma3_1b_minimal")
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd.extend(["--output-dir", str(output_dir)])
    
    print("💾 Minimal Disk Space Configuration:")
    print(f"  • No W&B logging")
    print(f"  • No tensorboard logs")  
    print(f"  • Minimal checkpointing")
    print(f"  • Cache in /tmp (cleared on reboot)")
    print(f"  • FP16 precision")
    print(f"  • Output: {output_dir}")
    print()
    
    print("🔧 Command:")
    print(" ".join(cmd))
    print()
    
    # Confirm execution
    response = input("Start minimal disk training? [Y/n]: ").strip().lower()
    if response and response not in ["y", "yes"]:
        print("❌ Training cancelled")
        return 0
    
    print("🎯 Starting minimal disk training...")
    print("💡 Tip: Model will be saved only at completion to save space")
    print("=" * 50)
    
    # Execute training
    try:
        result = subprocess.run(cmd, check=True)
        print("🎉 Training completed successfully!")
        print(f"📁 Model saved to: {output_dir}")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return 1


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""
Launch script for Gemma-3-1b-it fine-tuning with optimized settings.
Handles environment setup, argument parsing, and training execution.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(PROJECT_ROOT))


def check_requirements():
    """Check if required packages are installed."""
    required_packages = [
        "torch>=2.0.0",
        "transformers>=4.40.0", 
        "datasets>=2.14.0",
        "wandb",
        "accelerate",
    ]
    
    missing = []
    for package in required_packages:
        try:
            pkg_name = package.split(">=")[0]
            __import__(pkg_name.replace("-", "_"))
        except ImportError:
            missing.append(package)
    
    if missing:
        print("❌ Missing required packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\nInstall with: pip install " + " ".join(missing))
        return False
    
    return True


def setup_environment():
    """Setup environment variables and GPU optimizations."""
    # Memory optimizations
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # CUDA optimizations
    os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
    
    # HuggingFace cache (adjust as needed)
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
    
    print("✅ Environment configured")


def parse_args():
    """Parse launch arguments."""
    parser = argparse.ArgumentParser(description="Launch Gemma-3-1b-it training")
    
    # Quick presets
    parser.add_argument("--preset", type=str, choices=["quick", "full", "debug", "aggressive", "minimal-disk"],
                       default="full", help="Training preset")
    
    # W&B settings
    parser.add_argument("--wandb-project", type=str, 
                       default="gemma3-1b-anonymization",
                       help="W&B project name")
    parser.add_argument("--run-name", type=str, default=None,
                       help="W&B run name")
    parser.add_argument("--disable-wandb", action="store_true",
                       help="Disable W&B logging")
    
    # Training overrides
    parser.add_argument("--epochs", type=float, default=None,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Batch size per device")
    parser.add_argument("--learning-rate", type=float, default=None,
                       help="Learning rate")
    parser.add_argument("--max-seq-length", type=int, default=None,
                       help="Maximum sequence length")
    
    # Resume training
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint")
    
    # Debug mode
    parser.add_argument("--debug", action="store_true",
                       help="Enable debug mode")
    
    return parser.parse_args()


def get_preset_config(preset: str) -> dict:
    """Get configuration for different presets."""
    configs = {
        "debug": {
            "num_train_epochs": 1.0,
            "max_seq_length": 320,  # Optimized for 95% coverage + padding
            "per_device_train_batch_size": 8,  # Much larger batch possible
            "gradient_accumulation_steps": 2,
            "eval_steps": 50,
            "save_steps": 50,
            "logging_steps": 10,
            "early_stopping_patience": 1,
            "dataloader_num_workers": 2,
            "run_name": "debug-run",
        },
        "quick": {
            "num_train_epochs": 3.0,
            "max_seq_length": 400,  # Covers 99%+ of data
            "per_device_train_batch_size": 8,  # Larger batch for speed
            "gradient_accumulation_steps": 2,  # Reduced since batch is larger
            "eval_steps": 100,
            "save_steps": 100,
            "logging_steps": 50,
            "early_stopping_patience": 2,
            "run_name": "quick-test",
        },
        "full": {
            "num_train_epochs": 15.0,
            "max_seq_length": 1024,  # Conservative but covers all data
            "per_device_train_batch_size": 8,  # Optimized for RTX 5090
            "gradient_accumulation_steps": 2,  # Effective batch = 16
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "eval_steps": 150,  # More frequent evaluation
            "save_steps": 150,
            "logging_steps": 75,
            "early_stopping_patience": 3,
            "warmup_ratio": 0.03,
            "label_smoothing": 0.1,
            "run_name": "gemma1b-optimized-full",
        },
        "aggressive": {
            "num_train_epochs": 12.0,
            "max_seq_length": 320,  # Optimal 95% coverage
            "per_device_train_batch_size": 12,  # Very large batch
            "gradient_accumulation_steps": 2,   # Effective batch = 24
            "learning_rate": 3e-5,  # Higher LR for larger batches
            "weight_decay": 0.01,
            "eval_steps": 100,
            "save_steps": 100,
            "logging_steps": 50,
            "early_stopping_patience": 3,
            "warmup_ratio": 0.05,
            "label_smoothing": 0.1,
            "run_name": "gemma1b-aggressive-speed",
        },
        "minimal-disk": {
            "num_train_epochs": 8.0,
            "max_seq_length": 320,  # Optimal 95% coverage
            "per_device_train_batch_size": 8,  # Large batch
            "gradient_accumulation_steps": 2,   # Effective batch = 16
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "eval_steps": 1000,  # Very infrequent evaluation
            "save_steps": 10000,  # Save only at end
            "logging_steps": 200,
            "early_stopping_patience": 5,
            "warmup_ratio": 0.03,
            "label_smoothing": 0.1,
            "run_name": "gemma1b-minimal-disk",
            "save_total_limit": 1,  # Keep only 1 checkpoint
            "disable_wandb": True,  # Disable W&B to save disk space
        }
    }
    
    return configs.get(preset, configs["full"])


def build_command(args) -> list:
    """Build training command with arguments."""
    script_path = Path(__file__).parent / "train_gemma1b.py"
    
    # Start with base command
    cmd = [sys.executable, str(script_path)]
    
    # Get preset configuration
    config = get_preset_config(args.preset)
    
    # Apply preset
    for key, value in config.items():
        if key == "run_name" and args.run_name:
            continue  # Will be overridden below
        if key == "disable_wandb":
            if value:
                args.disable_wandb = True
            continue
        if key == "save_total_limit":
            cmd.extend(["--save-total-limit", str(value)])
        else:
            cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    
    # Apply overrides
    if args.epochs is not None:
        cmd.extend(["--num-train-epochs", str(args.epochs)])
    if args.batch_size is not None:
        cmd.extend(["--per-device-train-batch-size", str(args.batch_size)])
    if args.learning_rate is not None:
        cmd.extend(["--learning-rate", str(args.learning_rate)])
    if args.max_seq_length is not None:
        cmd.extend(["--max-seq-length", str(args.max_seq_length)])
    
    # W&B configuration
    if args.disable_wandb:
        cmd.append("--disable-wandb")
    else:
        cmd.extend(["--wandb-project", args.wandb_project])
        if args.run_name:
            cmd.extend(["--run-name", args.run_name])
    
    # Resume training
    if args.resume:
        cmd.extend(["--resume-from-checkpoint", args.resume])
    
    # Debug settings
    if args.debug:
        cmd.extend(["--log-level", "DEBUG"])
    
    # Enable memory optimizations
    cmd.extend([
        "--bf16",
        "--gradient-checkpointing",
        "--dataloader-num-workers", "2",
    ])
    
    return cmd


def main():
    """Main launch function."""
    print("🚀 Gemma-3-1b-it Fine-tuning Launcher")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Parse arguments
    args = parse_args()
    
    # Setup environment
    setup_environment()
    
    # Build command
    cmd = build_command(args)
    
    # Print configuration
    print(f"📋 Training Configuration:")
    print(f"  Preset: {args.preset}")
    print(f"  W&B Project: {args.wandb_project}")
    print(f"  Run Name: {args.run_name or 'Auto-generated'}")
    print(f"  W&B Enabled: {not args.disable_wandb}")
    if args.resume:
        print(f"  Resume from: {args.resume}")
    print()
    
    print("🔧 Command:")
    print(" ".join(cmd))
    print()
    
    # Confirm execution (skip in debug mode)
    if not args.debug:
        response = input("Start training? [Y/n]: ").strip().lower()
        if response and response not in ["y", "yes"]:
            print("❌ Training cancelled")
            sys.exit(0)
    
    print("🎯 Starting training...")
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
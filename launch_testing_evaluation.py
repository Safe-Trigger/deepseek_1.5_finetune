#!/usr/bin/env python3
"""
Launch script for Gemma-1b testing dataset evaluation.
"""

import argparse
import subprocess
import sys
from pathlib import Path

def find_gemma_models():
    """Find available Gemma models."""
    base_path = Path("models")
    models = []
    
    if base_path.exists():
        for model_dir in base_path.rglob("*gemma*"):
            if model_dir.is_dir() and (model_dir / "config.json").exists():
                models.append(str(model_dir))
    
    return models

def main():
    parser = argparse.ArgumentParser(description="Launch Gemma-1b testing evaluation")
    parser.add_argument("--model", type=str, help="Model path (auto-detected if not specified)")
    parser.add_argument("--max-samples", type=int, help="Maximum samples to evaluate")
    parser.add_argument("--save-frequency", type=int, default=10, 
                       help="Save results every N samples (default: 10)")
    parser.add_argument("--preset", choices=['quick', 'full'], default='quick',
                       help="Evaluation preset: quick (100 samples) or full (all samples)")
    
    args = parser.parse_args()
    
    # Auto-detect model if not specified
    if not args.model:
        models = find_gemma_models()
        if not models:
            print("❌ No Gemma models found. Please specify --model path")
            return 1
        args.model = models[0]
        print(f"📁 Auto-detected model: {args.model}")
    
    # Set preset parameters
    preset_params = {
        'quick': {'max_samples': 100, 'save_frequency': 5},
        'full': {'max_samples': None, 'save_frequency': 25}
    }
    
    preset = preset_params[args.preset]
    max_samples = args.max_samples or preset['max_samples']
    save_freq = args.save_frequency
    
    # Build command
    cmd = [
        "python3", 
        "gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_gemma1b_testing.py",
        "--model-path", args.model,
        "--save-frequency", str(save_freq)
    ]
    
    if max_samples:
        cmd.extend(["--max-samples", str(max_samples)])
    
    print(f"🔬 Gemma-1b Testing Dataset Evaluation")
    print(f"Model: {args.model}")
    print(f"Preset: {args.preset}")
    print(f"Max samples: {max_samples or 'all'}")
    print(f"Save frequency: every {save_freq} samples")
    print(f"Command: {' '.join(cmd)}")
    print("\n🚀 Starting evaluation...\n")
    
    # Run evaluation
    try:
        result = subprocess.run(cmd, check=True)
        print("\n✅ Evaluation completed successfully!")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Evaluation failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⏹️ Evaluation interrupted by user")
        return 130

if __name__ == "__main__":
    sys.exit(main())
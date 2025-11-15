#!/usr/bin/env python3
"""
Launch script for Gemma-1b model evaluation.
Provides easy interface for comprehensive model evaluation.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

def check_model_exists(model_path: Path) -> bool:
    """Check if the model exists."""
    if not model_path.exists():
        return False
    
    # Check for essential files
    required_files = ["config.json", "tokenizer.json"]
    for file_name in required_files:
        if not (model_path / file_name).exists():
            return False
    
    # Check for model weights
    weight_files = list(model_path.glob("*.safetensors")) + list(model_path.glob("pytorch_model*.bin"))
    return len(weight_files) > 0

def get_available_models() -> list:
    """Find available Gemma models."""
    model_dirs = [
        Path("models/gemma/gemma3_1b"),
        Path("models/gemma/gemma3_1b_minimal"),
        Path("models/gemma/gemma1b"),
        Path("models/base/models--google--gemma-3-1b-it"),
    ]
    
    available = []
    for model_dir in model_dirs:
        if check_model_exists(model_dir):
            available.append(model_dir)
    
    return available

def main():
    """Main launcher function."""
    parser = argparse.ArgumentParser(description="Launch Gemma-1b evaluation")
    
    # Quick presets
    parser.add_argument("--preset", type=str, choices=["quick", "full", "minimal"],
                       default="full", help="Evaluation preset")
    
    # Model selection
    parser.add_argument("--model-path", type=str, default=None,
                       help="Path to fine-tuned model")
    parser.add_argument("--list-models", action="store_true",
                       help="List available models")
    
    # Evaluation settings
    parser.add_argument("--max-samples", type=int, default=None,
                       help="Maximum samples to evaluate")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Output directory")
    
    args = parser.parse_args()
    
    # List models if requested
    if args.list_models:
        print("🔍 Available Gemma models:")
        models = get_available_models()
        if not models:
            print("  No models found!")
            return 1
        
        for i, model in enumerate(models, 1):
            print(f"  {i}. {model}")
        return 0
    
    # Find models if not specified
    if not args.model_path:
        models = get_available_models()
        if not models:
            print("❌ No Gemma models found!")
            print("Available locations checked:")
            print("  - models/gemma/gemma3_1b")
            print("  - models/gemma/gemma3_1b_minimal")
            print("  - models/base/models--google--gemma-3-1b-it")
            return 1
        
        # Use the first available model
        args.model_path = str(models[0])
        print(f"📁 Using model: {args.model_path}")
    
    # Verify model exists
    model_path = Path(args.model_path)
    if not check_model_exists(model_path):
        print(f"❌ Model not found or incomplete: {model_path}")
        return 1
    
    # Get preset configuration
    preset_configs = {
        "minimal": {
            "max_samples": 50,
            "output_dir": f"reports/gemma1b/minimal_{model_path.name}",
        },
        "quick": {
            "max_samples": 200,
            "output_dir": f"reports/gemma1b/quick_{model_path.name}",
        },
        "full": {
            "max_samples": 500,
            "output_dir": f"reports/gemma1b/full_{model_path.name}",
        },
    }
    
    config = preset_configs[args.preset]
    
    # Apply overrides
    if args.max_samples:
        config["max_samples"] = args.max_samples
    if args.output_dir:
        config["output_dir"] = args.output_dir
    
    # Build command
    script_path = Path(__file__).parent / "evaluate_gemma1b_comprehensive.py"
    cmd = [
        sys.executable, str(script_path),
        "--model-path", str(model_path),
        "--max-samples", str(config["max_samples"]),
        "--output-dir", config["output_dir"],
        "--temperature", "0.1",
        "--batch-size", "4",
    ]
    
    # Print configuration
    print("🔬 Gemma-1b Model Evaluation")
    print("=" * 50)
    print(f"Model: {model_path}")
    print(f"Preset: {args.preset}")
    print(f"Max samples: {config['max_samples']}")
    print(f"Output: {config['output_dir']}")
    print()
    
    # Confirm execution
    if args.preset != "minimal":
        response = input("Start evaluation? [Y/n]: ").strip().lower()
        if response and response not in ["y", "yes"]:
            print("❌ Evaluation cancelled")
            return 0
    
    print("🚀 Starting evaluation...")
    print("=" * 50)
    
    # Execute evaluation
    try:
        result = subprocess.run(cmd, check=True)
        print("🎉 Evaluation completed successfully!")
        print(f"📊 Results saved to: {config['output_dir']}")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"❌ Evaluation failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⏹️  Evaluation interrupted by user")
        return 1

if __name__ == "__main__":
    sys.exit(main())
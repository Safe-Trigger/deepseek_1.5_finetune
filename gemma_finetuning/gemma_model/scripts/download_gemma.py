#!/usr/bin/env python3
"""
Download Gemma-2-4b-it model from HuggingFace for fine-tuning.
This ensures the model is cached locally before starting training.
"""

import logging
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("download_gemma")

def download_model():
    """Download Gemma-3-4b-it model and tokenizer."""
    model_name = "google/gemma-3-4b-it"
    cache_dir = Path("models/base")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    LOGGER.info(f"Downloading Gemma model: {model_name}")
    LOGGER.info(f"Cache directory: {cache_dir}")
    
    try:
        # Download tokenizer first (smaller)
        LOGGER.info("Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            use_fast=True,
            trust_remote_code=True
        )
        LOGGER.info(f"✓ Tokenizer downloaded successfully. Vocab size: {len(tokenizer)}")
        
        # Download model
        LOGGER.info("Downloading model... (this may take several minutes)")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto" if torch.cuda.is_available() else "cpu"
        )
        
        # Get model info
        param_count = sum(p.numel() for p in model.parameters())
        LOGGER.info(f"✓ Model downloaded successfully!")
        LOGGER.info(f"Model parameters: {param_count:,}")
        LOGGER.info(f"Model dtype: {model.dtype}")
        
        # Test tokenization
        test_text = "Hello, this is a test."
        tokens = tokenizer(test_text, return_tensors="pt")
        LOGGER.info(f"✓ Tokenization test passed. Input length: {tokens['input_ids'].shape[1]} tokens")
        
        # Cleanup
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        LOGGER.info("✓ Gemma-2-4b-it model download completed successfully!")
        LOGGER.info(f"Model cached in: {cache_dir}")
        
    except Exception as exc:
        LOGGER.error(f"Failed to download model: {exc}")
        sys.exit(1)

def main():
    """Main download function."""
    LOGGER.info("="*60)
    LOGGER.info("GEMMA-2-4B-IT MODEL DOWNLOAD")
    LOGGER.info("="*60)
    
    # Check GPU availability
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        LOGGER.info(f"GPU detected: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        LOGGER.info("No GPU detected, using CPU")
    
    download_model()

if __name__ == "__main__":
    main()
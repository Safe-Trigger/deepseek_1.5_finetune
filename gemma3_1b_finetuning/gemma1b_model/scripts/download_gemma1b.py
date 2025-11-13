#!/usr/bin/env python3
"""
Download Gemma-3-1b-it model from HuggingFace for fine-tuning.
This ensures the model is cached locally before starting training.
"""

import logging
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("download_gemma1b")

def download_model():
    """Download Gemma-3-1b-it model and tokenizer."""
    model_name = "google/gemma-3-1b-it"
    cache_dir = Path("models/base")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    LOGGER.info(f"Downloading Gemma-3-1b-it model: {model_name}")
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
        LOGGER.info("Downloading model... (this may take a few minutes)")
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
        test_text = "Hello, this is a test for anonymization."
        tokens = tokenizer(test_text, return_tensors="pt")
        LOGGER.info(f"✓ Tokenization test passed. Input length: {tokens['input_ids'].shape[1]} tokens")
        
        # Test generation (quick test)
        with torch.no_grad():
            outputs = model.generate(
                tokens['input_ids'].to(model.device), 
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            LOGGER.info(f"✓ Generation test passed: '{generated_text[:50]}...'")
        
        # Cleanup
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        LOGGER.info("✓ Gemma-3-1b-it model download completed successfully!")
        LOGGER.info(f"Model cached in: {cache_dir}")
        
    except Exception as exc:
        LOGGER.error(f"Failed to download model: {exc}")
        sys.exit(1)

def main():
    """Main download function."""
    LOGGER.info("="*60)
    LOGGER.info("GEMMA-3-1B-IT MODEL DOWNLOAD")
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
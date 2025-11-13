"""Utility functions for Gemma fine-tuning."""
from typing import Optional
from transformers import AutoTokenizer

def ensure_special_tokens(tokenizer: AutoTokenizer, special_tokens: Optional[list] = None) -> int:
    """Add special tokens to tokenizer if not already present.
    
    For Gemma, we keep this minimal to avoid tokenizer issues.
    
    Returns:
        Number of tokens added.
    """
    if special_tokens is None:
        from .constants import GEMMA_SPECIAL_TOKENS
        special_tokens = GEMMA_SPECIAL_TOKENS
    
    if not special_tokens:
        return 0  # No special tokens to add for Gemma
    
    # Get current vocab
    current_vocab = set(tokenizer.get_vocab().keys())
    
    # Find tokens not in vocab
    missing_tokens = [token for token in special_tokens if token not in current_vocab]
    
    if not missing_tokens:
        return 0
    
    # Add missing tokens
    num_added = tokenizer.add_special_tokens({
        "additional_special_tokens": missing_tokens
    })
    
    return num_added
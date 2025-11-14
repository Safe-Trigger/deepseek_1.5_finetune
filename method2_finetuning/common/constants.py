"""Shared constants for Method 2 fine-tuning pipeline.

This module centralises the strict output template, special tokens, and helper
utilities that are shared across dataset preparation, training, and evaluation
scripts for Model 2 and Model 3.
"""
from __future__ import annotations

SPECIAL_TOKENS = [
    "<|need|>",
    "<|endneed|>",
    "<|anon|>",
    "<|endanon|>",
    "<|tech|>",
    "<|endtech|>",
]

STRICT_SYSTEM_PROMPT = (
    "You are an anonymization assistant. Do NOT produce chain-of-thought or internal reasoning. "
    "Return only the following three blocks in order, each on its own line:\n"
    "<|need|><Yes or No><|endneed|>\n"
    "<|anon|>Anonymized Text: ...<|endanon|>\n"
    "<|tech|>Techniques: ...<|endtech|>"
)

TEMPLATE_NEED_LABEL = "<|need|>{label}<|endneed|>"
TEMPLATE_ANON_SECTION = "<|anon|>{text}<|endanon|>"
TEMPLATE_TECH_SECTION = "<|tech|>{techniques}<|endtech|>"

STRICT_OUTPUT_TEMPLATE = (
    TEMPLATE_NEED_LABEL + "\n" + TEMPLATE_ANON_SECTION + "\n" + TEMPLATE_TECH_SECTION
)

DEFAULT_USER_PROMPT = (
    "Anonymize the following text, decide if anonymization is required, and list the techniques used.\n\n"
    "Text: {text}"
)

TECHNIQUE_NONE = "None"

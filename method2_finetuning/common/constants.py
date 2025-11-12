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

SINGLE_OUTPUT_SYSTEM_PROMPT = (
    "You are an anonymization assistant. Do NOT produce chain-of-thought or internal reasoning. "
    "If the text requires anonymization, output only the fully anonymized text. "
    "If it does not require anonymization, repeat the original text exactly. "
    "Do not add labels, commentary, or extra lines."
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

SINGLE_OUTPUT_USER_PROMPT = (
    "Anonymize the following text. If anonymization is not needed, return the text exactly as given. "
    "Provide only the final text and nothing else.\n\n"
    "Text: {text}"
)

TECHNIQUE_NONE = "None"

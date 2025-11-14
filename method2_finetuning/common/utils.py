"""Utility helpers shared across Method 2 scripts."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from transformers import PreTrainedTokenizerBase

from .constants import (
    SPECIAL_TOKENS,
    STRICT_OUTPUT_TEMPLATE,
    TEMPLATE_ANON_SECTION,
    TEMPLATE_NEED_LABEL,
    TEMPLATE_TECH_SECTION,
    TECHNIQUE_NONE,
)

TECH_SPLIT_RE = re.compile(r",|/|\band\b", flags=re.IGNORECASE)


def canonicalise_techniques(raw: Iterable[str]) -> List[str]:
    """Normalise technique labels into Title Case with canonical aliases."""

    aliases = {
        "generalisation": "Generalization",
        "generalization": "Generalization",
        "pseudonymisation": "Pseudonymise",
        "pseudonymization": "Pseudonymise",
        "masking": "Masking",
        "tokenisation": "Tokenization",
        "tokenization": "Tokenization",
        "suppression": "Suppression",
        "none": TECHNIQUE_NONE,
    }
    canonical = []
    for item in raw:
        cleaned = item.strip().strip(".;:")
        if not cleaned:
            continue
        key = cleaned.lower()
        canonical.append(aliases.get(key, cleaned.title()))
    return canonical or [TECHNIQUE_NONE]


def parse_technique_block(block: str) -> List[str]:
    parts = TECH_SPLIT_RE.split(block)
    return canonicalise_techniques(parts)


def build_output_text(need_label: str, anonymized_text: str, techniques: Sequence[str]) -> str:
    techniques_payload = "Techniques: " + " | ".join(techniques)
    anonymized_payload = f"Anonymized Text: {anonymized_text}" if anonymized_text else "Anonymized Text:"
    return STRICT_OUTPUT_TEMPLATE.format(
        label=need_label,
        text=anonymized_payload,
        techniques=techniques_payload,
    )


@dataclass
class ParsedOutput:
    need: str
    anonymized_text: str
    techniques: List[str]


def parse_model_output(output: str) -> ParsedOutput:
    """Parse the strict template from a model output string."""

    def _extract(start_token: str, end_token: str, block_name: str) -> str:
        pattern = re.escape(start_token) + r"(.*?)" + re.escape(end_token)
        match = re.search(pattern, output, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Missing {block_name} block")
        return match.group(1).strip()

    need_block = _extract("<|need|>", "<|endneed|>", "need")
    anon_block = _extract("<|anon|>", "<|endanon|>", "anonymized")
    tech_block = _extract("<|tech|>", "<|endtech|>", "techniques")

    need = need_block
    anonymized = anon_block.replace("Anonymized Text:", "", 1).strip()
    if anonymized.startswith("Anonymized Text:"):
        anonymized = anonymized[len("Anonymized Text:") :].strip()

    techniques_text = tech_block.replace("Techniques:", "", 1).strip()
    techniques = parse_technique_block(techniques_text)

    return ParsedOutput(need=need, anonymized_text=anonymized, techniques=techniques)


def ensure_special_tokens(tokenizer: PreTrainedTokenizerBase) -> None:
    """Add method2 special tokens to the tokenizer if they are missing."""

    if not set(SPECIAL_TOKENS).issubset(set(tokenizer.get_vocab().keys())):
        tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})


def mask_user_tokens(input_ids, attention_mask, tokenizer: PreTrainedTokenizerBase) -> List[int]:
    """Return labels vector masking user segments with -100."""

    labels = input_ids.clone()
    user_token_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if user_token_id is None:
        return labels  # fall back to full labels
    in_user = False
    for idx, token_id in enumerate(input_ids):
        if token_id == user_token_id:
            in_user = True
            labels[idx] = -100
            continue
        if in_user:
            if token_id == tokenizer.convert_tokens_to_ids("<|im_end|>"):
                labels[idx] = -100
                in_user = False
            else:
                labels[idx] = -100
    return labels


def validate_json_string(payload: str) -> bool:
    try:
        json.loads(payload)
        return True
    except json.JSONDecodeError:
        return False

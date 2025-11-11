#!/usr/bin/env python3
"""
Simple inference script for the finetuned DeepSeek-R1 Distill Qwen 1.5B model.

By default the script wraps user text in the fine-tuning prompt template::

    Does the following text require anonymization?\n\nText: <your text>

Pass --raw-prompt to use the provided prompt verbatim. The tool still supports
batched inputs, interactive mode, and optional streaming output.
"""

import argparse
import json
import re
import os
import sys
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


WORKSPACE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
DEFAULT_MODEL_DIR = os.path.join(
    WORKSPACE_ROOT,
    "models",
    "finetuned",
    "deepseek-r1-1p5b-model1",
)


def pick_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "auto":
        if torch.cuda.is_available():
            # Prefer bf16 when supported, else fp16
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        # CPU fallback
        return torch.float32
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_arg}")


def load_model_and_tokenizer(
    model_path: str,
    dtype: torch.dtype,
    attn_impl: Optional[str] = None,
):
    attn_kw = {}
    if attn_impl and attn_impl != "auto":
        # transformers >= 4.38 supports attn_implementation
        attn_kw["attn_implementation"] = attn_impl

    print(f"Loading tokenizer from: {model_path}")
    tok = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, trust_remote_code=True
    )

    print(
        f"Loading model from: {model_path} with dtype={dtype} on device_map=auto"
        + (f", attn={attn_kw.get('attn_implementation')}" if attn_kw else "")
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        **attn_kw,
    )

    # Ensure pad token is set
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def build_messages(content: str, system_prompt: str, raw_prompt: bool) -> List[dict]:
    if raw_prompt:
        messages: List[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        return messages

    template = "Does the following text require anonymization?\n\nText: {}"
    user_prompt = template.format(content.strip())
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def build_inputs_from_messages(tokenizer, messages: List[dict]):
    """Use chat template if available to build input ids for generation."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    # Fallback: naive concatenation
    text = "\n".join([f"{m.get('role','user')}: {m.get('content','')}" for m in messages])
    return tokenizer(text + "\nassistant:", return_tensors="pt").input_ids


def decode_label(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return "No"

    lowered = cleaned.lower()
    # Look for an explicit yes/no token to avoid accidental matches inside words like
    # "anonymization" that previously caused us to default to "No".
    match = re.search(r"\b(yes|no)\b", lowered)
    if match:
        token = match.group(1)
        return "Yes" if token == "yes" else "No"

    if lowered.startswith("yes"):
        return "Yes"
    if lowered.startswith("no"):
        return "No"

    return "No"


def generate_once(
    model,
    tokenizer,
    messages: List[dict],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
) -> str:
    input_ids = build_inputs_from_messages(tokenizer, messages).to(model.device)

    # Decide sampling vs greedy
    do_sample = temperature is not None and temperature > 0.0

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    model.eval()
    with torch.inference_mode():
        output_ids = model.generate(input_ids=input_ids, **gen_kwargs)

    # Non-stream: decode and try to split off prompt
    generated = output_ids[0][input_ids.shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_single_prompt(args, model, tokenizer):
    messages = build_messages(args.prompt, args.system, args.raw_prompt)
    raw_output = generate_once(
        model,
        tokenizer,
        messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )
    label = decode_label(raw_output)
    if args.show_raw:
        print(label)
        print(raw_output)
    else:
        print(label)


def run_batch_file(args, model, tokenizer):
    if not os.path.exists(args.input_file):
        raise FileNotFoundError(args.input_file)
    with open(args.input_file, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    for i, prompt in enumerate(lines, 1):
        if not prompt.strip():
            print("", flush=True)
            continue
        messages = build_messages(prompt, args.system, args.raw_prompt)
        raw_output = generate_once(
            model,
            tokenizer,
            messages,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        label = decode_label(raw_output)
        if args.jsonl:
            payload = {"input": prompt, "output": label}
            if args.show_raw:
                payload["raw"] = raw_output
            print(json.dumps(payload, ensure_ascii=False))
        else:
            if args.show_raw:
                print(label)
                print(raw_output)
            else:
                print(label)


def run_chat(args, model, tokenizer):
    while True:
        try:
            user_in = input("Text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_in.lower() in {"/exit", ":q", ":quit"}:
            break
        if not user_in:
            continue

        messages = build_messages(user_in, args.system, args.raw_prompt)
        raw_output = generate_once(
            model,
            tokenizer,
            messages,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        label = decode_label(raw_output)
        if args.show_raw:
            print(label)
            print(raw_output)
        else:
            print(label)


def parse_args():
    parser = argparse.ArgumentParser(description="Inference for finetuned DeepSeek-R1 1.5B")
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Path to the finetuned model directory",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", type=str, help="Single prompt to run")
    group.add_argument("--input-file", type=str, help="Path to a .txt file with one prompt per line")
    group.add_argument("--chat", action="store_true", help="Run interactive chat session")

    parser.add_argument("--system", type=str, default="", help="Optional system prompt for chat formatting")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--jsonl", action="store_true", help="When using --input-file, emit JSONL with input/output")
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Computation dtype",
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        default="auto",
        help="Attention implementation to pass to model (transformers attn_implementation)",
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Bypass the anonymization classification template and send prompts verbatim",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Also print the raw model completion after the Yes/No label",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dtype = pick_dtype(args.dtype)
    attn_impl = None if args.attn_impl == "auto" else args.attn_impl
    model, tokenizer = load_model_and_tokenizer(args.model_path, dtype=dtype, attn_impl=attn_impl)

    if args.prompt:
        run_single_prompt(args, model, tokenizer)
        return
    if args.input_file:
        run_batch_file(args, model, tokenizer)
        return
    if args.chat:
        run_chat(args, model, tokenizer)
        return


if __name__ == "__main__":
    main()

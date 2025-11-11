#!/usr/bin/env python3
"""Run inference against the Model 1 GGUF F16 export using llama.cpp.

By default all prompts are wrapped in the fine-tuning template::

    Does the following text require anonymization?\n\nText: <your text>

Use --raw-prompt to opt out when you need complete control of the prompt."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Iterable, List, Optional

try:
    from llama_cpp import Llama  # type: ignore
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "llama-cpp-python is required. Install it with `pip install llama-cpp-python` before running this script."
    ) from exc

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "inference" / "deepseek-r1-1p5b-model1" / "gguf" / "base" / "deepseek-r1-1p5b-model1.F16.gguf"
DEFAULT_TOKENIZER_PATH = ROOT / "models" / "finetuned" / "deepseek-r1-1p5b-model1"


warnings.filterwarnings("ignore", category=RuntimeWarning, module="llama_cpp")


@contextmanager
def suppress_llama_logs():
    buf_out = StringIO()
    buf_err = StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        yield


@dataclass
class GenerationConfig:
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    stream: bool


def load_tokenizer(path: Path):
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def build_messages(content: str, system_prompt: str, raw_prompt: bool) -> List[dict]:
    if raw_prompt:
        messages: List[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        return messages

    template = "Does the following text require anonymization?\n\nText: {}"
    question = template.format(content.strip())
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    return messages


def apply_chat_template(tokenizer, messages: List[dict]) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    rendered = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
    rendered.append("assistant:")
    return "\n".join(rendered)


def decode_label(text: str) -> str:
    cleaned = (text or "").strip()
    lowered = cleaned.lower()
    if lowered.startswith("yes"):
        return "Yes"
    if lowered.startswith("no"):
        return "No"
    if "yes" in lowered and "no" not in lowered:
        return "Yes"
    if "no" in lowered and "yes" not in lowered:
        return "No"
    return "No"


def run_completion(
    llama: Llama,
    tokenizer,
    messages: List[dict],
    cfg: GenerationConfig,
    stop_sequences: Optional[Iterable[str]],
) -> str:
    prompt = apply_chat_template(tokenizer, messages)
    if cfg.stream:
        text_out: List[str] = []
        with suppress_llama_logs():
            iterator = llama(
                prompt,
                max_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                top_k=cfg.top_k,
                repeat_penalty=cfg.repeat_penalty,
                stop=stop_sequences,
                stream=True,
            )
            for chunk in iterator:
                delta = chunk["choices"][0]["text"]
                text_out.append(delta)
        return "".join(text_out).strip()

    with suppress_llama_logs():
        response = llama(
            prompt,
            max_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repeat_penalty=cfg.repeat_penalty,
            stop=stop_sequences,
        )
    return response["choices"][0]["text"].strip()


def run_single_prompt(args, llama: Llama, tokenizer, cfg: GenerationConfig, stop_sequences: Optional[Iterable[str]]):
    messages = build_messages(args.prompt, args.system, args.raw_prompt)
    raw_output = run_completion(llama, tokenizer, messages, cfg, stop_sequences)
    label = decode_label(raw_output)
    if args.show_raw:
        print(label)
        print(raw_output)
    else:
        print(label)


def run_file_batch(args, llama: Llama, tokenizer, cfg: GenerationConfig, stop_sequences: Optional[Iterable[str]]):
    input_path = Path(args.input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            print()
            continue
        messages = build_messages(line, args.system, args.raw_prompt)
        raw_output = run_completion(llama, tokenizer, messages, cfg, stop_sequences)
        label = decode_label(raw_output)
        if args.jsonl:
            payload = {"input": line, "output": label}
            if args.show_raw:
                payload["raw"] = raw_output
            print(json.dumps(payload, ensure_ascii=False))
        else:
            if args.show_raw:
                print(label)
                print(raw_output)
            else:
                print(label)


def run_chat(args, llama: Llama, tokenizer, cfg: GenerationConfig, stop_sequences: Optional[Iterable[str]]):
    while True:
        try:
            user_input = input("Text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in {"/exit", ":q", ":quit"}:
            break
        if not user_input:
            continue
        messages = build_messages(user_input, args.system, args.raw_prompt)
        live_cfg = GenerationConfig(
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repeat_penalty=cfg.repeat_penalty,
            stream=args.stream or cfg.stream,
        )
        raw_output = run_completion(llama, tokenizer, messages, live_cfg, stop_sequences)
        label = decode_label(raw_output)
        if args.show_raw:
            print(label)
            print(raw_output)
        else:
            print(label)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference utility for the Model 1 GGUF F16 checkpoint")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to the GGUF F16 file")
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH, help="Tokenizer directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt", type=str, help="Single prompt text")
    group.add_argument("--input-file", type=str, help="Path to a file with one prompt per line")
    group.add_argument("--chat", action="store_true", help="Interactive chat mode")
    parser.add_argument("--system", type=str, default="", help="Optional system prompt")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p nucleus sampling")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff")
    parser.add_argument("--repeat-penalty", type=float, default=1.1, help="Repetition penalty applied by llama.cpp")
    parser.add_argument("--n-ctx", type=int, default=4096, help="Context window passed to llama.cpp")
    parser.add_argument("--n-threads", type=int, default=4, help="CPU threads llama.cpp may use")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="Number of layers to offload to GPU (if supported)")
    parser.add_argument("--jsonl", action="store_true", help="Emit JSONL when reading batched prompts")
    parser.add_argument("--stream", action="store_true", help="Stream tokens to stdout when possible")
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Bypass the anonymization classification template and use the prompt verbatim",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Also print the raw model completion after the Yes/No label",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if not args.model_path.exists():
        raise SystemExit(f"Model file not found: {args.model_path}")
    tokenizer = load_tokenizer(args.tokenizer_path)

    stop_tokens = [tok for tok in {tokenizer.eos_token or "", "<|im_end|>", "</s>"} if tok]
    stop_sequences: Optional[List[str]] = stop_tokens or None

    with suppress_llama_logs():
        llama = Llama(
            model_path=str(args.model_path),
            n_ctx=args.n_ctx,
            n_threads=args.n_threads,
            n_gpu_layers=args.n_gpu_layers,
            logits_all=False,
            use_mlock=False,
            embedding=False,
            verbose=False,
        )

    cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repeat_penalty=args.repeat_penalty,
        stream=args.stream,
    )

    try:
        if args.prompt:
            run_single_prompt(args, llama, tokenizer, cfg, stop_sequences)
        elif args.input_file:
            run_file_batch(args, llama, tokenizer, cfg, stop_sequences)
        elif args.chat:
            run_chat(args, llama, tokenizer, cfg, stop_sequences)
    finally:
        del llama


if __name__ == "__main__":
    main()

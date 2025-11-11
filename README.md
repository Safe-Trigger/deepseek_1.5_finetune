# Finetuned DeepSeek-R1 1.5B — Inference

This repo contains a finetuned DeepSeek-R1 Distill Qwen 1.5B model and supporting utilities.

- Finetuned model path: `models/finetuned/deepseek-r1-1p5b-finetuned`
- Inference script: `scripts/inference/infer.py`

## Quick start

Optional, if you haven't already installed deps:

```bash
pip install -r requirements.txt
```

Run a single prompt:

```bash
python scripts/inference/infer.py --prompt "Explain reinforcement learning in simple terms." --stream
```

Interactive chat:

```bash
python scripts/inference/infer.py --chat --system "You are a helpful AI assistant." --stream
```

Batch from a file (one prompt per line):

```bash
python scripts/inference/infer.py --input-file data/prompts.txt --jsonl > outputs.jsonl
```

## Export model files to a separate inference folder

If you want a clean folder with only the files needed for inference (useful for packaging or deployment), run:

```bash
python scripts/inference/export_inference_files.py \
	--src models/finetuned/deepseek-r1-1p5b-finetuned \
	--dst models/inference/deepseek-r1-1p5b-finetuned
```

Then point the inference script at the exported folder:

```bash
python scripts/inference/infer.py --model-path models/inference/deepseek-r1-1p5b-finetuned --prompt "Hello" --stream
```

## Options

- `--model-path`: Path to the local model folder (defaults to `models/finetuned/deepseek-r1-1p5b-finetuned`).
- `--max-new-tokens`: Length of the generated reply (default 512).
- `--temperature`, `--top-p`, `--repetition-penalty`: Sampling controls. Set `--temperature 0` for greedy.
- `--dtype`: One of `auto|bf16|fp16|fp32`. `auto` prefers bf16 on supporting GPUs, else fp16/32.
- `--attn-impl`: Attention backend (`auto|flash_attention_2|sdpa|eager`). Requires matching install for FA2.
- `--stream`: Stream tokens to stdout (best for `--chat` and single prompts).

## Notes

- The tokenizer/chat template from the finetuned folder is used automatically if present.
- GPU highly recommended. On CPU, consider shorter `--max-new-tokens` and `--temperature 0` for speed.
- If you hit CUDA OOM: lower `--max-new-tokens`, use `--dtype fp16`, or try a smaller batch (avoid `--input-file` with many long prompts).
- For Flash Attention 2, ensure your environment supports it; otherwise use the default or `--attn-impl sdpa`.

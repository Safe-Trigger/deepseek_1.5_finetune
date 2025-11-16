# Gemma-3-1B Method 2 / Model 3 Pipeline

This folder contains a self-contained pipeline for generating Method 2 / Model 3 datasets that only include rows marked **Need Anonymization = Yes** and for fine-tuning the **Gemma-3-1B** base model to emit the required JSON payload:

```json
{
  "pii": {
    "Name": ["John Doe"],
    "Address": ["123 Main St"]
  },
  "anonymization_technique": "generalization"
}
```

The scripts mirror the existing Gemma3 fine-tuning assets but keep changes isolated so the main pipeline remains untouched.

## Directory Layout

- `datasets/build_need_only_dataset.py` – Reads `dataset/dataset_10000.xlsx`, filters for rows that require anonymization, and writes chat-formatted JSONL splits with the strict Method 2 prompt plus the JSON assistant target.
- `datasets/build_original_anonymized_dataset.py` – New builder that feeds the model both the original prompt **and** its anonymized rewrite so it can learn to output the structured PII JSON.
- `datasets/gemma3_method2_train.jsonl` / `gemma3_method2_val.jsonl` – Legacy splits using only the original text.
- `datasets/gemma3_method2_original_anon_train.jsonl` / `gemma3_method2_original_anon_val.jsonl` – New splits that embed both original + anonymized text per record.
- `scripts/finetune_gemma3_method2.py` – Full-parameter fine-tuning entry point for Gemma-3-1B using either dataset variant, including early stopping and W&B logging hooks.

## 1. Build the Dataset (Need = Yes Only)

### Option A – Original Text Only (legacy)

```bash
cd /home/pa-llm/pa-llm/deepseek_1.5_finetune
source .venv/bin/activate  # if not already active
python method2_finetuning/model3/gemma3_method2/datasets/build_need_only_dataset.py \
  --excel-path dataset/dataset_10000.xlsx \
  --output-dir method2_finetuning/model3/gemma3_method2/datasets \
  --train-ratio 0.8 \
  --seed 42
```

Key behaviors:
- Pulls from every workbook sheet but only keeps rows with **Need Anonymization = Yes**.
- Parses the existing `Output` JSON column into the required `{ "pii": ..., "anonymization_technique": ... }` structure.
- Applies the strict Method 2 system message and user template so each record already matches the tokenizer chat template.
- Emits just the chat `messages` plus the assistant JSON response—no extra metadata payload is stored in the JSONL lines.

### Option B – Original + Anonymized Text Inputs (recommended for PII extraction)

```bash
cd /home/pa-llm/pa-llm/deepseek_1.5_finetune
source .venv/bin/activate
python method2_finetuning/model3/gemma3_method2/datasets/build_original_anonymized_dataset.py \
  --excel-path dataset/dataset_10000.xlsx \
  --output-dir method2_finetuning/model3/gemma3_method2/datasets \
  --train-ratio 0.8 \
  --seed 42
```

Key behaviors:
- Uses the `Improved Prompt` column (anonymized rewrite) along with the original text so the model learns to reason over both.
- Still restricts to **Need = Yes** rows so every example contains PII to recover.
- Enforces a JSON-only assistant response of the exact format you provided (`pii` plus `anonymization_technique`).
- Drops the metadata block entirely, keeping the dataset leaner for instruction-tuned models that only expect chat transcripts.

## 2. Fine-tune Gemma-3-1B on Method 2 / Model 3

```bash
cd /home/pa-llm/pa-llm/deepseek_1.5_finetune
source .venv/bin/activate
python method2_finetuning/model3/gemma3_method2/scripts/finetune_gemma3_method2.py \
  --model-name google/gemma-3-1b-it \
  --cache-dir models/base \
  --train-file method2_finetuning/model3/gemma3_method2/datasets/gemma3_method2_original_anon_train.jsonl \
  --eval-file method2_finetuning/model3/gemma3_method2/datasets/gemma3_method2_original_anon_val.jsonl \
  --output-dir models/finetuned/gemma3_method2_model3 \
  --gradient-checkpointing \
  --bf16
```

Highlights:
- Trains directly on the Method 2 chat format (system prompt + original/anonymized pair + JSON assistant response).
- Masks the instruction tokens so only the assistant response contributes to the loss.
- Supports bfloat16 / float16, gradient checkpointing, and W&B logging out of the box.

### Important Arguments

- `--per-device-train-batch-size` / `--gradient-accumulation-steps` control the effective batch size for Gemma-3-1B memory limits.
- `--wandb-project` and `--wandb-entity` attach runs to your tracking workspace (omit or pass `--disable-wandb` to skip).
- `--early-stopping-patience` / `--early-stopping-threshold` stop training when validation loss plateaus.

## 3. Expected Outputs

After training, the best checkpoint plus tokenizer is saved under `models/finetuned/gemma3_method2_model3/`. The model produces the JSON structure shown above, ensuring the `pii` dictionary mirrors the workbook labels and the `anonymization_technique` matches the provided column (defaulting to `generalization` if missing).

## 4. Next Steps

- Evaluate the resulting checkpoint with your preferred Method 3 evaluation harness.
- If you need mixed `Need = No` coverage, regenerate datasets with the older builder; this folder intentionally focuses on the "Need" subset the user requested.
- Update deployment tooling to point at the new fine-tuned directory once metrics look good.

# LoRA Model2 Evaluation Script - Updated Prompt Configuration

## Summary of Changes

The evaluation script has been updated to use the **exact system prompt and chat template** from the Gemma3 Method2 Model2 LoRA fine-tuned model.

### System Prompt (from training)
```
You are an anonymization assistant. First detect whether the text contains personally identifiable or sensitive information. If none is present, return the original text unchanged. If PII is present, anonymize using only one or more of these techniques: Generalization, Masking, Pseudonymization. Choose technique(s) based on context and privacy/utility tradeoff; do not invent facts. Output ONLY the anonymized text, without any explanations or labels.
```

### Chat Template Implementation
The Gemma3 chat template has the following behavior:
- If first message is **system**, it combines with the second **user** message in a single user turn
- Format: `<start_of_turn>user\n{system_content} {user_content}<end_of_turn>\n`
- Then model response turn: `<start_of_turn>model\n`

**Key Implementation in `format_chat_messages()`:**
```python
# System + User combined in one turn
<start_of_turn>user
{system_prompt} {original_text}<end_of_turn>
<start_of_turn>model
```

### Response Parsing Strategy
Since the model is trained to output **ONLY the anonymized text without explanations or labels**, the evaluation script:

1. **Compares original vs. model output** to determine if anonymization occurred
2. **Similarity scoring**: Uses word overlap to detect if texts are > 90% similar
3. **Decision logic**:
   - **No** = Original and output are nearly identical (≤90% different)
   - **Yes** = Output is significantly different from original
   - **Unknown** = Empty or invalid response
   - **Error** = Generation error

### Training Data Format
The model was trained with the following message structure:
```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an anonymization assistant..."
    },
    {
      "role": "user",
      "content": "Original text to anonymize"
    },
    {
      "role": "assistant",
      "content": "Anonymized version of the text"
    }
  ]
}
```

### Evaluation Workflow
1. Load LoRA model from: `/models/finetuned/gemma3_method2_model2_lora/checkpoint-1400`
2. For each test sample:
   - Format prompt with system prompt + user text
   - Generate anonymized output
   - Compare original vs. output to determine "Need Anonymization"
3. Compute metrics:
   - Classification accuracy
   - BLEU & ROUGE scores
   - Confusion matrix

### How to Run
```bash
cd /home/pa-llm/pa-llm/deepseek_1.5_finetune

# Evaluate 10 samples (default)
python gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_lora_model2_testing.py

# Evaluate all samples
python gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_lora_model2_testing.py --max-samples None
OR
python gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_lora_model2_testing.py --max-samples all

# Custom parameters
python gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_lora_model2_testing.py \
  --max-samples 50 \
  --temperature 0.1 \
  --max-new-tokens 256 \
  --output-dir reports/lora_model2_eval
```

### Output Files
 - `final_lora_testing_results.xlsx` - Main results with predictions (Excel)
  - Columns: sample_id, original_text, improved_prompt, need_anonymization_ground_truth, pred_need_anonymization, model_response, full_model_response, timestamp
- `full_model_responses.jsonl` - Complete model responses for detailed analysis
- `evaluation_metrics.json` - Classification and text quality metrics
  - Text quality metrics compare `full_model_response` (model output) with `improved_prompt` (ground-truth) using BLEU/ROUGE.

### Key Differences from Previous Version
1. ✅ Uses exact training system prompt (not a generic prompt)
2. ✅ Implements correct Gemma3 chat template (system + user combined)
3. ✅ Determines "Need Anonymization" by text comparison (not response parsing)
4. ✅ Matches the actual training data format
5. ✅ Appropriate for comparing model output vs. expected behavior

## Converting the LoRA Checkpoint to GGUF

The `convert_lora_model2_to_gguf.py` helper merges the Method2 Model2 LoRA adapter with the base HF checkpoint and then reuses the llama.cpp toolchain to produce the GGUF variants that we evaluate elsewhere in the repo.

- **Merged model location:** By default the merged weights land under `models/merged/gemma3_method2_model2_lora/`, the LoRA weights are sourced from the evaluation checkpoint `models/finetuned/gemma3_method2_model2_lora/checkpoint-1400/`, and the GGUF artifacts now appear in `models/inference/gemma3_method2_model3/gguf/` to line up with the Method3 inference bundle.
- **Base model checkpoint:** The base HF checkpoint used for merging is `models/finetuned/gemma3_method2_model2/checkpoint-1400` by default.
- **Quantization variants:** You get the base precision (F16/F32/BF16) plus the K-block types (`Q2_K` through `Q8_0`) and an optional AWQ folder if you keep AWQ artifacts.
- **llama.cpp dependency:** Point `--llama-cpp-dir` at a build that contains `convert-hf-to-gguf.py`, `quantize`, and `convert-awq-to-gguf.py` (or set `LLAMA_CPP_PATH`).
- **AWQ optional:** Skip 4-bit AWQ with `--skip-awq` or enable it with defaults that use your `data/gemma3_train.jsonl` calibration corpus.

### Example Conversion
```
python gemma3_1b_finetuning/gemma1b_model/scripts/convert_lora_model2_to_gguf.py \
  --llama-cpp-dir /opt/llama.cpp \
  --force \
  --base-precision f16 \
  --quant-types Q2_K Q3_K_M Q3_K_L Q4_K_M Q4_K_S Q5_K_M \
  --skip-awq
```

To include AWQ you can rerun the command without `--skip-awq` and optionally pass `--keep-awq-artifacts` if you’d like to inspect the temporary quantized checkpoint.

This pipeline ensures the LoRA model used for evaluation matches the GGUF suites that stakeholders use for inference benchmarks.

## Evaluating LoRA GGUF Variants

Use `evaluate_lora_model2_gguf_variants.py` to score every GGUF checkpoint produced for the LoRA model using the **exact same metrics** as the HF/PEFT evaluator above (Need Anonymization classification + BLEU/ROUGE):

```bash
python gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_lora_model2_gguf_variants.py \
  --gguf-dir models/inference/gemma3_method2_model3/gguf \
  --test-file dataset/testing/testing_dataset.xlsx \
  --output-dir reports/lora_model2_gguf_evaluation
```

Key outputs under `--output-dir`:

- `predictions_by_variant.xlsx` – aggregated workbook (one sheet per variant) with the same columns as the HF evaluator.
- `<variant>/` folders – contain `*_final_results.xlsx` and `*_responses.jsonl` for each quantization.
- `lora_model2_gguf_metrics.json` – per-variant classification + BLEU/ROUGE metrics plus timing stats.

Additional flags mirror the GGUF workflow (e.g., `--include-variants`, `--skip-variants`, `--max-samples`, `--n-gpu-layers`, `--top-p`). This makes it easy to compare HF LoRA vs. every GGUF export apples-to-apples.

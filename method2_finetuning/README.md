# Method 2 Fine-Tuning Pipeline

This directory contains the second-generation anonymization workflow. The goal
is to train models that always answer with a strict, machine-parseable template
using the special tokens `<|need|>`, `<|anon|>`, and `<|tech|>`.

High-level layout:

```
method2_finetuning/
  common/                # Shared helpers (special tokens, parser utilities)
  model2/
    datasets/
      build_method2_sft_dataset.py  # Converts legacy Model 2 data into strict-template conversations
    scripts/
      train_full_sft.py             # Full-parameter SFT with assistant-only loss
      evaluate_variants.py          # Deterministic evaluation / compliance checks
      quantize_to_gguf.py           # Wrapper around canonical GGUF toolchain
  model3/
    datasets/                       # Placeholder for Model 3 conversion scripts
    scripts/                        # Placeholder for Model 3 training/eval tools
```

The Model 3 folders mirror Model 2 so we can bring the structured pipeline over
once Model 2 is verified.

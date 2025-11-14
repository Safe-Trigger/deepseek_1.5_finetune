# Method 2 – Model 3 Roadmap

This directory mirrors the Method 2 layout for the entity-extraction model. The
scripts in `model2/` should be used as references when porting Model 3 to the
strict special-token template. Planned components:

- `datasets/` – converters that turn the PI-extraction data into the
  `<|need|>/<|anon|>/<|tech|>` format (or a JSON variant tailored to Model 3).
- `scripts/train_full_sft.py` – full-parameter supervised fine-tuning with
  assistant-only loss masking.
- `scripts/evaluate_variants.py` – evaluation harness measuring entity-level
  precision/recall, structural compliance, and JSON validity.
- `scripts/quantize_to_gguf.py` – wrapper around the shared quantisation
  pipeline for producing llama.cpp artefacts.

Model 3 work will reuse `method2_finetuning/common` for shared constants and
parsers once the dataset converter is finalised.

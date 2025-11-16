# Gemma-3 Method 2 Model 3 — GGUF Conversion

Quick links and essential commands for converting the fine-tuned model to efficient GGUF formats.

## Files

- **`convert_to_gguf.py`** — Main conversion script (comprehensive with all options)
- **`convert_to_gguf_wrapper.py`** — Convenience wrapper (simpler interface)
- **`GGUF_CONVERSION_GUIDE.md`** — Detailed guide with troubleshooting, performance data, and examples

## Quick Commands

### Setup (One-Time)

```bash
# Clone and build llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
cd ..
export LLAMA_CPP_PATH=$(pwd)/llama.cpp
```

### Fastest Conversion (Recommended for First-Time)

```bash
cd /home/pa-llm/pa-llm/deepseek_1.5_finetune

python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --skip-awq \
  --quant-types Q4_K_M Q5_K_M
```

**Time:** ~5-10 minutes | **Output:** 2 GGUF variants (~2.6 GB total)

### Full Conversion (All Variants + AWQ)

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp
```

**Time:** ~45-60 minutes | **Output:** 11 GGUF variants + AWQ (~14 GB total)

### Selective Variants (Custom)

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --skip-awq \
  --quant-types Q2_K Q4_K_M Q8_0
```

## Output Location

All GGUF files are saved to:
```
models/inference/gemma3_method2_model3/gguf/
```

Structure:
```
Q2_K/      gemma3_method2_model3.Q2_K.gguf         (~0.5 GB)
Q4_K_M/    gemma3_method2_model3.Q4_K_M.gguf       (~1.1 GB)  ← Recommended
Q5_K_M/    gemma3_method2_model3.Q5_K_M.gguf       (~1.5 GB)
Q8_0/      gemma3_method2_model3.Q8_0.gguf         (~2.4 GB)
AWQ/       gemma3_method2_model3.AWQ.gguf          (~1.1 GB)
base/      gemma3_method2_model3.F16.gguf          (~3.0 GB)
```

## Testing with llama.cpp

```bash
./llama.cpp/build/bin/main \
  -m models/inference/gemma3_method2_model3/gguf/Q4_K_M/gemma3_method2_model3.Q4_K_M.gguf \
  -p "Your prompt" \
  -n 512 \
  -t $(nproc)
```

## Testing with Python

```bash
pip install llama-cpp-python

python3 << 'EOF'
from llama_cpp import Llama

llm = Llama(
    model_path="models/inference/gemma3_method2_model3/gguf/Q4_K_M/gemma3_method2_model3.Q4_K_M.gguf",
    n_gpu_layers=-1,
)
print(llm("Hello, how are you?", max_tokens=50)["choices"][0]["text"])
EOF
```

## Evaluating GGUF Variants & Resuming Metrics

Run the parallel evaluation harness to score every GGUF variant:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/evaluate_gguf_variants.py \
  --gguf-dir models/inference/gemma3_method2_model3/gguf \
  --output-dir reports/method3_gguf_evaluation
```

If inference finished previously but the process was interrupted before metrics were generated, reuse the
stored `predictions_by_variant.xlsx` instead of rerunning llama.cpp:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/evaluate_gguf_variants.py \
  --output-dir reports/method3_gguf_evaluation \
  --metrics-only \
  --predictions-file reports/method3_gguf_evaluation/predictions_by_variant.xlsx
```
This skips all inference and rebuilds the metrics JSON/plots directly from the saved predictions workbook.

## Common Issues

| Error | Solution |
|-------|----------|
| `quantize binary not found` | Build llama.cpp (see Setup above) |
| `No module named 'autoawq'` | Run `pip install autoawq` or use `--skip-awq` |
| `Out of memory` | Use `--skip-awq` and/or reduce `--quant-types` |
| Conversion is slow | This is normal; skip AWQ (`--skip-awq`) to speed up |

## Help & Options

Full help:
```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py --help
```

Detailed guide:
```bash
less method2_finetuning/model3/gemma3_method2/GGUF_CONVERSION_GUIDE.md
```

## Quantization Types at a Glance

| Type | Best For | Size |
|------|----------|------|
| **Q2_K** | Extreme size constraints | 0.5 GB |
| **Q4_K_M** | General purpose (Recommended) | 1.1 GB |
| **Q5_K_M** | Higher quality inference | 1.5 GB |
| **Q8_0** | Highest quality, large RAM | 2.4 GB |
| **AWQ** | Optimized 4-bit | 1.1 GB |

## Environment Variables

```bash
export LLAMA_CPP_PATH=/path/to/llama.cpp
# Then you can omit --llama-cpp-dir
```

---

**Next:** Read `GGUF_CONVERSION_GUIDE.md` for complete documentation.

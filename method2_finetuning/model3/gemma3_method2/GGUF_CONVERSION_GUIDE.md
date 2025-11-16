# GGUF Conversion Guide for Gemma-3 Method 2 Model 3

## Overview

This guide explains how to convert the fine-tuned Gemma-3 Method 2 Model 3 from Hugging Face format to GGUF (GGML Unified Format) for efficient inference on CPU and edge devices.

## What is GGUF?

GGUF is a quantized model format optimized for:
- **CPU inference** via `llama.cpp`
- **Reduced memory footprint** through quantization (4-bit, 5-bit, 8-bit variants)
- **Portable deployment** across platforms
- **Fast inference** on consumer hardware

## Quantization Types Explained

The script generates multiple quantization variants, each with different trade-offs:

| Type | Bits | Size Reduction | Quality | Use Case |
|------|------|----------------|---------|----------|
| **Q2_K** | ~2.3 | ↓↓↓ Very High | ↓↓ Low | Minimal footprint, ultra-fast |
| **Q3_K_S** | ~3.0 | ↓↓ High | ↓ Fair | Severely constrained devices |
| **Q3_K_M** | ~3.0 | ↓↓ High | ↓ Fair | Constrained devices |
| **Q3_K_L** | ~3.0 | ↓↓ High | ↓↓ Good | Constrained devices, better quality |
| **Q4_K_S** | ~4.0 | ↓ Medium | ↑↑ Good | **Recommended for most** (fast+quality) |
| **Q4_K_M** | ~4.0 | ↓ Medium | ↑↑↑ Very Good | **Popular default** (balanced) |
| **Q4_K_L** | ~4.0 | ↓ Medium | ↑↑↑ Very Good | Better quality, slightly slower |
| **Q5_K_S** | ~5.0 | ↓ Small | ↑↑↑ Very Good | Near-lossless with compression |
| **Q5_K_M** | ~5.0 | ↓ Small | ↑↑↑↑ Excellent | Near-lossless inference |
| **Q6_K** | ~6.0 | ↓ Minimal | ↑↑↑↑↑ Excellent | High-fidelity, still compressed |
| **Q8_0** | ~8.0 | ↓ Minimal | ↑↑↑↑↑↑ Near-Original | Highest quality (requires more RAM) |
| **AWQ** | ~4.0 | ↓ Medium | ↑↑↑↑ Excellent | Optimized 4-bit via AutoAWQ |

## Prerequisites

1. **llama.cpp** repository cloned and built:
   ```bash
   git clone https://github.com/ggerganov/llama.cpp.git
   cd llama.cpp
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j$(nproc)
   ```

2. **Python dependencies** (install once):
   ```bash
   pip install openpyxl transformers torch  # Already in your environment
   ```

3. **For AWQ support** (optional, required only if `--skip-awq` is not set):
   ```bash
   pip install autoawq
   ```

## Quick Start

### Basic Conversion (Fast, Recommended)

Convert to common quantization types, skip AWQ:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --skip-awq \
  --quant-types Q4_K_M Q5_K_M Q8_0
```

**Estimated time:** 10-20 minutes (depends on Q8_0 quantization)

### Full Conversion (Includes AWQ)

Convert to all variants, including AWQ 4-bit:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp
```

**Estimated time:** 40-60 minutes (AWQ calibration + quantization takes significant time)

### Using Environment Variable

Avoid repeating `--llama-cpp-dir`:

```bash
export LLAMA_CPP_PATH=/path/to/llama.cpp
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py
```

## Output Folder Structure

After conversion, your GGUF artifacts are organized as:

```
models/
  inference/
    gemma3_method2_model3/
      gguf/
        ├── base/
        │   └── gemma3_method2_model3.F16.gguf          (Base, ~3.0 GB)
        ├── Q2_K/
        │   └── gemma3_method2_model3.Q2_K.gguf         (~0.5 GB)
        ├── Q3_K_S/
        │   └── gemma3_method2_model3.Q3_K_S.gguf       (~0.7 GB)
        ├── Q3_K_M/
        │   └── gemma3_method2_model3.Q3_K_M.gguf       (~0.8 GB)
        ├── Q3_K_L/
        │   └── gemma3_method2_model3.Q3_K_L.gguf       (~0.9 GB)
        ├── Q4_K_S/
        │   └── gemma3_method2_model3.Q4_K_S.gguf       (~1.0 GB)
        ├── Q4_K_M/
        │   └── gemma3_method2_model3.Q4_K_M.gguf       (~1.1 GB) ← Popular
        ├── Q4_K_L/
        │   └── gemma3_method2_model3.Q4_K_L.gguf       (~1.2 GB)
        ├── Q5_K_S/
        │   └── gemma3_method2_model3.Q5_K_S.gguf       (~1.4 GB)
        ├── Q5_K_M/
        │   └── gemma3_method2_model3.Q5_K_M.gguf       (~1.5 GB)
        ├── Q6_K/
        │   └── gemma3_method2_model3.Q6_K.gguf         (~1.8 GB)
        ├── Q8_0/
        │   └── gemma3_method2_model3.Q8_0.gguf         (~2.4 GB)
        └── AWQ/
            └── gemma3_method2_model3.AWQ.gguf          (~1.1 GB)
```

## Advanced Usage

### Custom Quantization Types Only

Generate only specific variants (faster):

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --quant-types Q4_K_M Q5_K_M \
  --skip-awq
```

### Use F32 Base Instead of F16

For maximum fidelity before quantization:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --base-precision f32 \
  --skip-awq
```

### AWQ With Custom Calibration Data

Provide custom JSONL for AWQ calibration (improves quality):

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --calib-path /path/to/custom_data.jsonl \
  --calib-samples 256
```

### Overwrite Existing Artifacts

Regenerate with `--force`:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --force \
  --skip-awq
```

### Custom Output Directory

Save artifacts elsewhere:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --output-dir /mnt/large_drive/gguf_models/gemma3_method2_model3 \
  --skip-awq
```

## AWQ Options (for Quality Tuning)

### Use GEMV Backend (Faster Inference, Slightly Lower Quality)

```bash
python ... --awq-version GEMV
```

### Adjust Calibration Parameters

```bash
python ... \
  --awq-group-size 64 \
  --awq-calib-batch-size 32 \
  --awq-calib-seq-len 2048 \
  --awq-clip-scale 1.0
```

### Keep Intermediate AWQ Quantized Model

```bash
python ... --keep-awq-artifacts
```

This saves the intermediate `_awq_tmp` directory for debugging or further processing.

### Cache on CPU (Less VRAM, Slower Calibration)

```bash
python ... --awq-cache-on-cpu
```

Useful if your GPU doesn't have enough VRAM for AWQ calibration.

## Using the Wrapper Script

Alternatively, use the convenience wrapper:

```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf_wrapper.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --extra-args --skip-awq --quant-types Q4_K_M Q5_K_M
```

## Running Inference with GGUF Models

### Using llama.cpp CLI

```bash
./llama.cpp/build/bin/main \
  -m models/inference/gemma3_method2_model3/gguf/Q4_K_M/gemma3_method2_model3.Q4_K_M.gguf \
  -n 512 \
  --prompt "Your prompt here"
```

### Using Python (llama-cpp-python)

```bash
pip install llama-cpp-python
```

```python
from llama_cpp import Llama

llm = Llama(
    model_path="models/inference/gemma3_method2_model3/gguf/Q4_K_M/gemma3_method2_model3.Q4_K_M.gguf",
    n_gpu_layers=-1,  # Use GPU if available
    n_ctx=2048,
)

response = llm(
    "Your prompt here",
    max_tokens=512,
    temperature=0.7,
)
print(response["choices"][0]["text"])
```

## Troubleshooting

### Error: "quantize binary not found"

**Solution:** Build llama.cpp:
```bash
cd /path/to/llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### Error: "convert-hf-to-gguf.py not found"

**Solution:** Ensure your llama.cpp directory is complete and matches the version installed. The script should be in `llama.cpp/` or `llama.cpp/scripts/`.

### Error: "autoawq" import fails

**Solution:** Install AWQ dependencies or skip AWQ:
```bash
pip install autoawq
# OR
python ... --skip-awq
```

### Out of Memory During AWQ Quantization

**Solution:** Reduce batch size or cache on CPU:
```bash
python ... --awq-calib-batch-size 8 --awq-cache-on-cpu
```

### Conversion Takes Very Long

**Solution:** Skip AWQ and/or reduce quantization types:
```bash
python ... --skip-awq --quant-types Q4_K_M Q5_K_M
```

## Performance Characteristics (Gemma-3 1.5B)

Typical performance on CPU (8-core):

| Variant | Size | Load Time | Tokens/sec | Memory |
|---------|------|-----------|------------|--------|
| Q2_K | 0.5 GB | 2s | 8 | 1.5 GB |
| Q4_K_M | 1.1 GB | 5s | 5 | 2.5 GB |
| Q5_K_M | 1.5 GB | 7s | 3 | 3.0 GB |
| Q8_0 | 2.4 GB | 10s | 2 | 3.5 GB |

*Note: Speeds vary based on CPU, RAM, and other system factors.*

## Next Steps

1. **Choose a quantization** (Q4_K_M is recommended for first-timers)
2. **Run conversion** with the Quick Start command
3. **Test inference** using the provided `llama.cpp` or Python examples
4. **Benchmark** different quantization types for your use case
5. **Deploy** the optimal variant to your production environment

## Script Reference

### Main Script Arguments

```
--model-dir           Path to fine-tuned HF model
--output-dir          Destination for GGUF artifacts
--model-name          Name in GGUF metadata
--llama-cpp-dir       Path to llama.cpp checkout (required)
--base-precision      {f32, f16, bf16} for base GGUF (default: f16)
--quant-types         Space-separated quantization types
--force               Overwrite existing files
--skip-awq            Skip AWQ quantization
--calib-path          JSONL file for AWQ calibration
--calib-samples       Number of samples for AWQ calibration
--awq-*               Additional AWQ fine-tuning options
--log-level           {DEBUG, INFO, WARNING, ERROR}
```

For full details, run:
```bash
python method2_finetuning/model3/gemma3_method2/scripts/convert_to_gguf.py --help
```

---

**Last Updated:** November 15, 2025  
**Model:** Gemma-3 1.5B Method 2 Model 3  
**Status:** Production Ready

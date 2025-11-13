# Gemma-3-1b-it Fine-tuning for Anonymization

This directory contains a complete setup for fine-tuning Google's Gemma-3-1b-it model on text anonymization tasks.

## 🏗️ Directory Structure

```
gemma3_1b_finetuning/
├── gemma1b_model/
│   ├── datasets/
│   │   ├── build_gemma1b_dataset.py    # Dataset builder
│   │   ├── gemma1b_train.jsonl         # Training data (7,999 samples)
│   │   └── gemma1b_val.jsonl           # Validation data (2,001 samples)
│   └── scripts/
│       ├── download_gemma1b.py         # Model download script
│       ├── train_gemma1b.py            # Full training script
│       ├── evaluate_gemma1b.py         # Evaluation script
│       └── launch_training.py          # Training launcher
└── common/
    └── constants.py                    # Shared constants and configs
```

## 🚀 Quick Start

### 1. Download Model (if not already done)
```bash
cd /path/to/deepseek_1.5_finetune
python3 gemma3_1b_finetuning/gemma1b_model/scripts/download_gemma1b.py
```

### 2. Build Dataset (if not already done)
```bash
python3 gemma3_1b_finetuning/gemma1b_model/datasets/build_gemma1b_dataset.py
```

### 3. Start Training

#### Option A: Quick Launch (Recommended)
```bash
# Full training with W&B logging
python3 gemma3_1b_finetuning/gemma1b_model/scripts/launch_training.py --preset full

# Quick test run
python3 gemma3_1b_finetuning/gemma1b_model/scripts/launch_training.py --preset quick

# Debug mode (minimal training)
python3 gemma3_1b_finetuning/gemma1b_model/scripts/launch_training.py --preset debug
```

#### Option B: Direct Training
```bash
python3 gemma3_1b_finetuning/gemma1b_model/scripts/train_gemma1b.py \
  --num-train-epochs 15.0 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 2e-5 \
  --bf16 \
  --gradient-checkpointing \
  --wandb-project "gemma3-1b-anonymization"
```

### 4. Evaluate Model
```bash
python3 gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_gemma1b.py \
  --model-path models/gemma/gemma3_1b \
  --max-samples 100
```

## 📊 Model Specifications

- **Model**: Google Gemma-3-1b-it (1 billion parameters)
- **Size**: ~2.0 GB download
- **Context Length**: 1536 tokens (optimized for memory)
- **Training**: Full fine-tuning with early stopping
- **Memory**: Optimized for RTX 5090 (31.4GB)

## ⚙️ Training Configuration

### Memory Optimizations
- **BF16 precision** for reduced memory usage
- **Gradient checkpointing** enabled
- **Batch size**: 4 per device
- **Gradient accumulation**: 4 steps
- **Effective batch size**: 16

### Advanced Features
- **Early stopping** (patience=3, threshold=0.01)
- **W&B logging** with comprehensive metrics
- **Label smoothing** (0.1) for better generalization
- **Cosine learning rate schedule** with warmup
- **Gradient clipping** for training stability

### Performance Optimizations
- **Group by length** for efficient batching
- **SDPA attention** implementation
- **Memory-efficient data loading**
- **Optimized tokenization** with proper masking

## 📈 Training Presets

### Debug Mode (`--preset debug`)
- **Epochs**: 1
- **Sequence Length**: 512
- **Batch Size**: 2
- **Purpose**: Quick testing and debugging

### Quick Test (`--preset quick`) 
- **Epochs**: 3
- **Sequence Length**: 1024
- **Batch Size**: 4
- **Purpose**: Fast iteration and validation

### Full Training (`--preset full`)
- **Epochs**: 15
- **Sequence Length**: 1536
- **Batch Size**: 4
- **Purpose**: Complete fine-tuning for production

## 🎯 Expected Performance

### Training Speed (RTX 5090)
- **1B model**: ~2-3 samples/second
- **Memory usage**: ~8-12 GB GPU memory
- **Training time**: ~3-4 hours for full training

### Model Capabilities
- **Faster inference** vs 4B model
- **Lower memory requirements**
- **Good anonymization quality** for most tasks
- **Suitable for production deployment**

## 📝 W&B Integration

The training script automatically logs:
- **Training/validation loss**
- **Learning rate schedules**
- **Memory usage metrics**
- **Training speed (samples/sec)**
- **Model gradients and weights**
- **Early stopping events**

Configure W&B:
```bash
# Set W&B API key
export WANDB_API_KEY="your_api_key_here"

# Or disable W&B
python3 scripts/launch_training.py --disable-wandb
```

## 🔧 Customization

### Learning Rate Tuning
```bash
# Higher LR for faster convergence
--learning-rate 5e-5

# Lower LR for stability
--learning-rate 1e-5
```

### Memory Optimization
```bash
# Reduce batch size for lower memory
--per-device-train-batch-size 2 --gradient-accumulation-steps 8

# Increase for faster training (if memory allows)
--per-device-train-batch-size 6 --gradient-accumulation-steps 3
```

### Sequence Length Adjustment
```bash
# Shorter sequences for speed
--max-seq-length 1024

# Longer sequences for complex examples
--max-seq-length 2048
```

## 📂 Output Structure

After training, you'll have:
```
models/gemma/gemma3_1b/
├── config.json              # Model configuration
├── model.safetensors         # Model weights
├── tokenizer.json           # Tokenizer
├── tokenizer_config.json    # Tokenizer config
├── training_args.bin        # Training arguments
└── trainer_state.json       # Training state
```

## 🐛 Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
--per-device-train-batch-size 2

# Enable gradient checkpointing
--gradient-checkpointing

# Use FP16 instead of BF16
--fp16 --no-bf16
```

### Training Too Slow
```bash
# Increase batch size (if memory allows)
--per-device-train-batch-size 6

# Reduce sequence length
--max-seq-length 1024

# Use more workers
--dataloader-num-workers 4
```

### Poor Convergence
```bash
# Increase learning rate
--learning-rate 5e-5

# Reduce label smoothing
--label-smoothing 0.05

# Increase warmup
--warmup-ratio 0.1
```

## 🆚 Comparison with Gemma-4B

| Metric | Gemma-1B | Gemma-4B |
|--------|----------|----------|
| Parameters | 1B | 4B |
| Download Size | ~2.0 GB | ~8.6 GB |
| Memory Usage | ~8-12 GB | ~20-28 GB |
| Training Speed | 2-3 samples/sec | 1-1.5 samples/sec |
| Inference Speed | ~2x faster | Baseline |
| Quality | Good | Better |
| Use Case | Speed-critical | Quality-critical |

## 📊 Performance Expectations

### Anonymization Quality
- **BLEU Score**: ~15-25% (compared to references)
- **ROUGE-L**: ~35-45%
- **Exact Match**: ~5-15%
- **Word Overlap**: ~60-75%

### Training Metrics
- **Final Train Loss**: ~0.5-1.0
- **Final Val Loss**: ~0.8-1.2
- **Convergence**: Usually within 10-12 epochs

Choose Gemma-1B for speed and efficiency, Gemma-4B for maximum quality!
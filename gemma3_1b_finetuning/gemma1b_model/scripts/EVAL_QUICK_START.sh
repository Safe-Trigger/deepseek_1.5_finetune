#!/bin/bash
# Quick start guide for evaluating LoRA Model2

PROJECT_DIR="/home/pa-llm/pa-llm/deepseek_1.5_finetune"
SCRIPT="$PROJECT_DIR/gemma3_1b_finetuning/gemma1b_model/scripts/evaluate_lora_model2_testing.py"

echo "======================================"
echo "LoRA Model2 Testing Evaluation"
echo "======================================"
echo ""

# Check if script exists
if [ ! -f "$SCRIPT" ]; then
    echo "❌ Script not found: $SCRIPT"
    exit 1
fi

echo "✅ Script found"
echo "📝 Model: Gemma3 Method2 Model2 LoRA (checkpoint-1400)"
echo "📊 Testing Dataset: dataset/testing/testing_dataset.xlsx"
echo ""

# Show available commands
echo "Available Commands:"
echo ""
echo "1. Evaluate 10 samples (default):"
echo "   python3 $SCRIPT"
echo ""
echo "2. Evaluate all samples:"
echo "   python3 $SCRIPT --max-samples None"
echo ""
echo "3. Evaluate 50 samples with custom output:"
echo "   python3 $SCRIPT --max-samples 50 --output-dir reports/eval_v1"
echo ""
echo "4. Full example with all parameters:"
echo "   python3 $SCRIPT \\"
echo "     --max-samples 100 \\"
echo "     --temperature 0.1 \\"
echo "     --max-new-tokens 256 \\"
echo "     --output-dir reports/lora_model2_eval_v1 \\"
echo "     --save-frequency 5"
echo ""
echo "======================================"
echo "Output will be saved to: reports/lora_model2_testing/ (Excel .xlsx)"
echo "======================================"

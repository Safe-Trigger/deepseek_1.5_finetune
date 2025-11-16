#!/usr/bin/env python3
"""
Evaluation script for Gemma3 Method2 Model2 LoRA fine-tuned model.
Uses the testing dataset to evaluate model performance on anonymization task.
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Configuration
MODEL_PATH = Path("/home/pa-llm/pa-llm/deepseek_1.5_finetune/models/finetuned/gemma3_method2_model2_lora/checkpoint-1400")
DATA_PATH = Path("/home/pa-llm/pa-llm/deepseek_1.5_finetune/data/model2_val.jsonl")


def load_model_and_tokenizer(model_path: Path, device: str = "cuda"):
    """Load the LoRA model and tokenizer."""
    logger.info(f"Loading model from {model_path}")
    
    # Determine data type
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load model with PEFT
    model = AutoPeftModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=device,
        offload_folder="offload",
    )
    
    model.eval()
    logger.info(f"Model loaded successfully on {device}")
    
    return model, tokenizer


def format_chat_message(messages: List[Dict[str, str]]) -> str:
    """
    Format messages according to Gemma3 chat template.
    Format: <bos_token><start_of_turn>user\n{user_content}<end_of_turn>\n<start_of_turn>model\n
    """
    formatted = ""
    
    for message in messages:
        role = message["role"]
        content = message["content"].strip()
        
        if role == "user":
            formatted += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "assistant":
            formatted += f"<start_of_turn>model\n{content}<end_of_turn>\n"
    
    # Add model turn prefix for generation
    formatted += "<start_of_turn>model\n"
    
    return formatted


def generate_response(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> str:
    """Generate response from the model."""
    # Format input
    input_text = format_chat_message(messages)
    
    # Tokenize
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the model response part
    if "<start_of_turn>model" in response:
        response = response.split("<start_of_turn>model\n")[-1]
    if "<end_of_turn>" in response:
        response = response.split("<end_of_turn>")[0]
    
    return response.strip()


def load_evaluation_data(data_path: Path, num_samples: Optional[int] = None) -> List[Dict]:
    """Load evaluation data from JSONL file."""
    logger.info(f"Loading data from {data_path}")
    
    samples = []
    with open(data_path, "r") as f:
        for i, line in enumerate(f):
            if num_samples and i >= num_samples:
                break
            try:
                data = json.loads(line.strip())
                samples.append(data)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse line {i}: {e}")
                continue
    
    logger.info(f"Loaded {len(samples)} samples")
    return samples


def evaluate_sample(model, tokenizer, sample: Dict) -> Dict:
    """Evaluate a single sample."""
    messages = sample.get("messages", [])
    
    if len(messages) < 2:
        logger.warning(f"Sample has insufficient messages: {len(messages)}")
        return {
            "error": "insufficient_messages",
            "sample": sample,
        }
    
    # Extract user prompt and expected response
    user_message = messages[0]
    expected_response = messages[1]
    
    if user_message["role"] != "user" or expected_response["role"] != "assistant":
        logger.warning("Message roles are not in expected order")
        return {
            "error": "incorrect_message_roles",
            "sample": sample,
        }
    
    # Generate response
    try:
        generated_response = generate_response(
            model,
            tokenizer,
            [user_message],
            max_new_tokens=512,
            temperature=0.1,  # Use lower temperature for more deterministic output
        )
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        return {
            "error": f"generation_error: {str(e)}",
            "sample": sample,
        }
    
    # Get expected response
    expected_text = expected_response["content"]
    
    return {
        "user_prompt": user_message["content"][:200],  # Truncate for readability
        "expected_response": expected_text[:200],
        "generated_response": generated_response[:200],
        "full_generated": generated_response,
        "full_expected": expected_text,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Gemma3 Method2 Model2 LoRA")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help=f"Path to the LoRA model (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_PATH,
        help=f"Path to the validation data (default: {DATA_PATH})",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to evaluate (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./evaluation_results"),
        help="Output directory for results (default: ./evaluation_results)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (default: cuda)",
    )
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model and tokenizer
    try:
        model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return
    
    # Load evaluation data
    try:
        eval_samples = load_evaluation_data(args.data_path, num_samples=args.num_samples)
    except Exception as e:
        logger.error(f"Failed to load evaluation data: {e}")
        return
    
    if not eval_samples:
        logger.error("No evaluation samples loaded")
        return
    
    # Evaluate samples
    logger.info(f"Evaluating {len(eval_samples)} samples...")
    results = []
    errors = []
    
    for idx, sample in enumerate(eval_samples):
        logger.info(f"Evaluating sample {idx + 1}/{len(eval_samples)}")
        
        try:
            result = evaluate_sample(model, tokenizer, sample)
            
            if "error" in result:
                errors.append(result)
                logger.warning(f"Sample {idx + 1} error: {result['error']}")
            else:
                results.append(result)
                logger.info(f"Sample {idx + 1} completed successfully")
        except Exception as e:
            logger.error(f"Error evaluating sample {idx + 1}: {e}")
            errors.append({
                "sample_idx": idx,
                "error": str(e),
            })
    
    # Save results
    output_file = args.output_dir / "evaluation_results.json"
    with open(output_file, "w") as f:
        json.dump({
            "model_path": str(args.model_path),
            "data_path": str(args.data_path),
            "num_samples_evaluated": len(results),
            "num_errors": len(errors),
            "results": results,
            "errors": errors,
        }, f, indent=2)
    
    logger.info(f"Results saved to {output_file}")
    
    # Print summary
    logger.info("=" * 80)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total samples: {len(eval_samples)}")
    logger.info(f"Successfully evaluated: {len(results)}")
    logger.info(f"Errors: {len(errors)}")
    logger.info(f"Success rate: {100 * len(results) / len(eval_samples):.2f}%")
    
    # Print sample results
    if results:
        logger.info("\n" + "=" * 80)
        logger.info("SAMPLE RESULTS (First 3)")
        logger.info("=" * 80)
        for i, result in enumerate(results[:3]):
            logger.info(f"\nSample {i + 1}:")
            logger.info(f"User Prompt: {result['user_prompt']}...")
            logger.info(f"Expected: {result['expected_response']}...")
            logger.info(f"Generated: {result['generated_response']}...")


if __name__ == "__main__":
    main()

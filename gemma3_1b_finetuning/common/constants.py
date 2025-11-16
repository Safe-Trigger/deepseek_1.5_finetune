"""Constants for Gemma-3-1b-it fine-tuning on anonymization task."""

# System prompt for clean anonymization training
GEMMA1B_SYSTEM_PROMPT = (
    "You are an anonymization assistant. First detect whether the text contains personally identifiable or sensitive information. If none is present, return the original text unchanged. If PII is present, anonymize using only one or more of these techniques: Generalization, Masking, Pseudonymization. Choose technique(s) based on context and privacy/utility tradeoff; do not invent facts. Output ONLY the anonymized text, without any explanations or labels."
)

# Inference-time system prompt
GEMMA1B_INFERENCE_PROMPT = (
    "You are an anonymization assistant. Given a text, output only the anonymized version. "
    "Do not include reasoning, commentary, or explanations."
)

# User prompt template
GEMMA1B_USER_TEMPLATE = "{text}"

# Assistant response template
GEMMA1B_ASSISTANT_TEMPLATE = "{anonymized_text}"

# Sheet to area mapping
SHEET_AREA_MAP = {
    "medical & demographic pii": "health",
    "location & contact info": "personal", 
    "financial & identification info": "finance",
    "employment education & social c": "career",
    "internal document prompts": "legal",
}

# Default Excel path
DEFAULT_EXCEL_PATH = "/home/pa-llm/pa-llm/deepseek_1.5_finetune/dataset/dataset_10000.xlsx"

# Special tokens for Gemma (if needed)
GEMMA_SPECIAL_TOKENS = [
    "<|need|>",
    "<|anon|>", 
    "<|tech|>",
]

# Model and dataset configuration for Gemma-3-1b
GEMMA1B_MODEL_CONFIG = {
    "model_name": "google/gemma-3-1b-it",
    "max_seq_length": 1536,  # Optimized for 1B model
    "batch_size": 4,
    "gradient_accumulation": 4,
    "learning_rate": 2e-5,
    "num_epochs": 15.0,
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "label_smoothing": 0.1,
    "dropout": 0.1,
    "max_grad_norm": 1.0,
}

# Training configuration optimized for RTX 5090 with 1B model
GEMMA1B_TRAINING_CONFIG = {
    "early_stopping_patience": 3,
    "early_stopping_threshold": 0.01,
    "eval_steps": 200,
    "save_steps": 200,
    "logging_steps": 100,
    "save_total_limit": 3,
    "dataloader_num_workers": 2,
    "gradient_checkpointing": True,
    "group_by_length": True,
}

# Paths and directories
GEMMA1B_PATHS = {
    "base_model": "google/gemma-3-1b-it",
    "cache_dir": "models/base",
    "output_dir": "models/gemma/gemma3_1b",
    "train_file": "gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_train.jsonl",
    "val_file": "gemma3_1b_finetuning/gemma1b_model/datasets/gemma1b_val.jsonl",
}

# W&B configuration for Gemma-1b experiments
GEMMA1B_WANDB_CONFIG = {
    "project": "gemma3-1b-anonymization",
    "entity": None,  # Set this if you have a W&B team
    "tags": ["gemma-3", "1b-model", "anonymization", "fine-tuning"],
    "notes": "Fine-tuning Gemma-3-1b-it for text anonymization task with optimized memory usage",
}

# Data preprocessing constants
GEMMA1B_DATA_CONFIG = {
    "train_split_ratio": 0.8,
    "val_split_ratio": 0.2,
    "min_text_length": 10,
    "max_text_length": 1200,  # Adjusted for 1B model
    "shuffle_seed": 42,
}

# Evaluation configuration
GEMMA1B_EVAL_CONFIG = {
    "metrics": ["bleu", "rouge", "meteor", "bert_score"],
    "generation_max_length": 1024,
    "generation_temperature": 0.1,
    "generation_top_p": 0.9,
    "generation_do_sample": False,  # Deterministic for evaluation
}

# Memory optimization settings for RTX 5090 + 1B model
GEMMA1B_MEMORY_CONFIG = {
    "use_flash_attention": True,
    "torch_compile": False,  # Keep off for stability
    "gradient_checkpointing": True,
    "low_cpu_mem_usage": True,
    "pin_memory": False,
    "pad_to_multiple_of": 8,
}
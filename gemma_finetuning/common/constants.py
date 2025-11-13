"""Constants for Gemma fine-tuning: Clean anonymization-only dataset generation and training."""

# System prompt for training and inference - Gemma optimized
GEMMA_SYSTEM_PROMPT = (
    "You are an anonymization model. You receive text that may contain sensitive or personal "
    "information. Return only the fully anonymized text. Do NOT include reasoning, commentary, or labels."
)

# Inference-time system prompt (more explicit)
GEMMA_INFERENCE_PROMPT = (
    "You are an anonymization assistant. Given a text, output only the anonymized version. "
    "Do not include reasoning, commentary, or explanations."
)

# User prompt template for consistent formatting
GEMMA_USER_TEMPLATE = "Original: {text}"

# Assistant response template
GEMMA_ASSISTANT_TEMPLATE = "Anonymized: {anonymized_text}"

# Special tokens for Gemma (minimal set to avoid tokenizer issues)
GEMMA_SPECIAL_TOKENS = []

# Sheet to area mapping (reused from other methods)
SHEET_AREA_MAP = {
    "medical & demographic pii": "health",
    "location & contact info": "personal", 
    "financial & identification info": "finance",
    "employment education & social c": "career",
    "internal document prompts": "legal",
}

# Default model and paths for Gemma-2-4b-it
DEFAULT_MODEL_NAME = "google/gemma-2-4b-it"
DEFAULT_EXCEL_PATH = "/home/pa-llm/pa-llm/deepseek_1.5_finetune/dataset/dataset_10000.xlsx"
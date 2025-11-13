"""Constants for Method 3: Clean anonymization-only dataset generation and training."""

# System prompt for training and inference
METHOD3_SYSTEM_PROMPT = (
    "You are an anonymization model. You receive text that may contain sensitive or personal "
    "information. Return only the fully anonymized text. Do NOT include reasoning, commentary, or labels."
)

# Inference-time system prompt (more explicit)
METHOD3_INFERENCE_PROMPT = (
    "You are an anonymization assistant. Given a text, output only the anonymized version. "
    "Do not include reasoning, commentary, or explanations."
)

# User prompt template for consistent formatting
METHOD3_USER_TEMPLATE = "Original: {text}"

# Assistant response template
METHOD3_ASSISTANT_TEMPLATE = "Anonymized: {anonymized_text}"

# Special tokens (if needed for tokenizer)
SPECIAL_TOKENS = [
    "<|need|>",
    "<|anon|>", 
    "<|tech|>",
]

# Sheet to area mapping (reused from Method 2)
SHEET_AREA_MAP = {
    "medical & demographic pii": "health",
    "location & contact info": "personal", 
    "financial & identification info": "finance",
    "employment education & social c": "career",
    "internal document prompts": "legal",
}

# Default Excel path
DEFAULT_EXCEL_PATH = "/home/pa-llm/pa-llm/deepseek_1.5_finetune/dataset/dataset_10000.xlsx"

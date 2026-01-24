"""
Paraphrasing prompt templates for different LLMs.

Each model has a specific instruction format that must be followed
for optimal paraphrasing quality.
"""

from typing import Dict

# =============================================================================
# Prompt Templates
# =============================================================================

PARAPHRASE_PROMPTS: Dict[str, str] = {
    # Mistral-7B-Instruct format
    "mistral-7b": """<s>[INST] Paraphrase the following text while preserving its meaning and approximate length. Output only the paraphrased text without any explanations, introductions, or conclusions.

Text to paraphrase:
{text}

[/INST]""",

    # Qwen2-7B-Instruct format
    "qwen2-7b": """<|im_start|>system
You are a helpful assistant that paraphrases text while preserving meaning and length. Output only the paraphrased text without any additional commentary.<|im_end|>
<|im_start|>user
Paraphrase the following text. Output only the paraphrased text:

{text}<|im_end|>
<|im_start|>assistant
""",

    # Gemma-7B-IT format
    "gemma-7b": """<start_of_turn>user
Paraphrase the following text while preserving its meaning and approximate length. Output only the paraphrased text without any explanations.

Text to paraphrase:
{text}<end_of_turn>
<start_of_turn>model
""",
}

# Alternative, more aggressive paraphrasing prompts
AGGRESSIVE_PARAPHRASE_PROMPTS: Dict[str, str] = {
    "mistral-7b": """<s>[INST] Completely rewrite the following text using different words and sentence structures while keeping the same meaning. Be creative with your word choices. Output only the rewritten text.

Text:
{text}

[/INST]""",

    "qwen2-7b": """<|im_start|>system
You are a creative writer who rewrites text using entirely different words and structures while preserving meaning.<|im_end|>
<|im_start|>user
Completely rewrite this text using different vocabulary and sentence structures:

{text}<|im_end|>
<|im_start|>assistant
""",

    "gemma-7b": """<start_of_turn>user
Completely rewrite the following text using entirely different words and sentence structures while preserving the meaning. Be creative. Output only the rewritten text.

{text}<end_of_turn>
<start_of_turn>model
""",
}

# Simple prompts (fallback)
SIMPLE_PARAPHRASE_PROMPTS: Dict[str, str] = {
    "mistral-7b": """<s>[INST] Paraphrase this text:

{text}

[/INST]""",

    "qwen2-7b": """<|im_start|>user
Paraphrase this text:

{text}<|im_end|>
<|im_start|>assistant
""",

    "gemma-7b": """<start_of_turn>user
Paraphrase this text:

{text}<end_of_turn>
<start_of_turn>model
""",
}


# =============================================================================
# Helper Functions
# =============================================================================

def get_prompt_template(
        model_name: str,
        style: str = "default"
) -> str:
    """
    Get the prompt template for a specific model.

    Args:
        model_name: Name of the paraphrasing model
        style: Prompt style ('default', 'aggressive', 'simple')

    Returns:
        Prompt template string with {text} placeholder

    Raises:
        ValueError: If model_name or style is not recognized
    """
    # Select prompt dictionary based on style
    if style == "default":
        prompts = PARAPHRASE_PROMPTS
    elif style == "aggressive":
        prompts = AGGRESSIVE_PARAPHRASE_PROMPTS
    elif style == "simple":
        prompts = SIMPLE_PARAPHRASE_PROMPTS
    else:
        raise ValueError(f"Unknown prompt style: {style}")

    # Get template for model
    if model_name not in prompts:
        available = list(prompts.keys())
        raise ValueError(
            f"No prompt template for model: {model_name}. "
            f"Available: {available}"
        )

    return prompts[model_name]


def format_prompt(
        text: str,
        model_name: str,
        style: str = "default"
) -> str:
    """
    Format a prompt with the given text.

    Args:
        text: Text to paraphrase
        model_name: Name of the paraphrasing model
        style: Prompt style

    Returns:
        Formatted prompt ready for model input
    """
    template = get_prompt_template(model_name, style)
    return template.format(text=text)


def get_stop_tokens(model_name: str) -> list:
    """
    Get stop tokens for a specific model.

    Args:
        model_name: Name of the paraphrasing model

    Returns:
        List of stop token strings
    """
    stop_tokens = {
        "mistral-7b": ["</s>", "[INST]", "[/INST]"],
        "qwen2-7b": ["<|im_end|>", "<|im_start|>"],
        "gemma-7b": ["<end_of_turn>", "<start_of_turn>"],
    }

    return stop_tokens.get(model_name, [])
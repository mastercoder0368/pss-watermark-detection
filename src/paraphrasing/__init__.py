"""
Paraphrasing utilities for PSS Watermark Detection.

This module provides paraphrasing capabilities using multiple LLMs
(Mistral-7B, Qwen2-7B, Gemma-7B) for testing watermark robustness.

Classes:
    - Paraphraser: Multi-model paraphraser with iterative support
    
Functions:
    - paraphrase_text: Paraphrase a single text
    - paraphrase_texts: Paraphrase multiple texts
    - get_available_paraphrasers: Get list of available paraphrasers
"""

from .paraphraser import (
    Paraphraser,
    paraphrase_text,
    paraphrase_texts,
    get_available_paraphrasers,
)
from .prompts import PARAPHRASE_PROMPTS, get_prompt_template

__all__ = [
    "Paraphraser",
    "paraphrase_text",
    "paraphrase_texts",
    "get_available_paraphrasers",
    "PARAPHRASE_PROMPTS",
    "get_prompt_template",
]
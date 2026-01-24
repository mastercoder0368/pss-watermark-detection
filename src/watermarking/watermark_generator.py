# =============================================================================
# Watermark Generator
# =============================================================================
# High-level watermark generation with multi-LLM support.
# =============================================================================
#
# NOTE: This file should replace or update your existing watermark_generator.py
# Key modifications for ICML 2026:
#   1. Added support for multiple LLMs (Llama-2, Llama-3, Qwen2)
#   2. Added LLM factory pattern for easy model switching
#   3. Improved batch generation support
#   4. Added progress tracking and logging
#   5. Consistent interface with other modules
#
# =============================================================================

"""
Watermark generator with multi-LLM support.

This module provides high-level interfaces for generating watermarked text
using various LLMs (Llama-2, Llama-3, Qwen2).
"""

import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    LogitsProcessor,
)
from tqdm import tqdm

from .greenlist import GreenlistWatermark

logger = logging.getLogger(__name__)

# =============================================================================
# LLM Configuration
# =============================================================================

LLM_CONFIGS = {
    "llama-2-7b": {
        "model_id": "meta-llama/Llama-2-7b-hf",
        "tokenizer_id": "meta-llama/Llama-2-7b-hf",
        "torch_dtype": torch.float16,
        "trust_remote_code": False,
    },
    "llama-3-8b": {
        "model_id": "meta-llama/Meta-Llama-3-8B",
        "tokenizer_id": "meta-llama/Meta-Llama-3-8B",
        "torch_dtype": torch.float16,
        "trust_remote_code": False,
    },
    "qwen2-7b": {
        "model_id": "Qwen/Qwen2-7B",
        "tokenizer_id": "Qwen/Qwen2-7B",
        "torch_dtype": torch.float16,
        "trust_remote_code": True,
    },
}


# =============================================================================
# Watermark Logits Processor
# =============================================================================

class WatermarkLogitsProcessor(LogitsProcessor):
    """
    Logits processor that applies watermark during generation.

    This processor is used with HuggingFace's generate() method to
    apply the greenlist watermark bias to logits.
    """

    def __init__(
            self,
            watermark: GreenlistWatermark,
            tokenizer: AutoTokenizer
    ):
        """
        Initialize the logits processor.

        Args:
            watermark: GreenlistWatermark instance
            tokenizer: Tokenizer for the model
        """
        self.watermark = watermark
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size

    def __call__(
            self,
            input_ids: torch.LongTensor,
            scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """
        Apply watermark to logits.

        Args:
            input_ids: Generated token IDs so far, shape (batch_size, seq_len)
            scores: Logits for next token, shape (batch_size, vocab_size)

        Returns:
            Modified logits with watermark bias
        """
        # Process each sequence in the batch
        for i in range(input_ids.shape[0]):
            context_tokens = input_ids[i].tolist()
            greenlist_mask = self.watermark.get_greenlist(
                context_tokens, self.vocab_size
            )
            scores[i, greenlist_mask] += self.watermark.delta

        return scores


# =============================================================================
# Watermark Generator
# =============================================================================

class WatermarkGenerator:
    """
    High-level watermark generator with multi-LLM support.

    This class provides a unified interface for generating watermarked text
    using various LLMs. It handles model loading, watermark application,
    and batch generation.

    Attributes:
        llm_name: Name of the LLM to use
        gamma: Greenlist proportion
        delta: Logit bias for green tokens

    Example:
        >>> generator = WatermarkGenerator(llm_name="llama-3-8b", gamma=0.25)
        >>> texts = generator.generate(prompts, max_new_tokens=1500)
    """

    def __init__(
            self,
            llm_name: str = "llama-3-8b",
            gamma: float = 0.25,
            delta: float = 1.5,
            hash_key: int = 15485863,
            device: str = "cuda",
            cache_dir: Optional[str] = None
    ):
        """
        Initialize the watermark generator.

        Args:
            llm_name: Name of LLM (llama-2-7b, llama-3-8b, qwen2-7b)
            gamma: Greenlist proportion
            delta: Logit bias for green tokens
            hash_key: Hash key for reproducibility
            device: Device to use (cuda, cpu)
            cache_dir: Directory to cache model weights
        """
        self.llm_name = llm_name
        self.gamma = gamma
        self.delta = delta
        self.hash_key = hash_key
        self.device = device
        self.cache_dir = cache_dir

        # Get LLM config
        if llm_name not in LLM_CONFIGS:
            available = list(LLM_CONFIGS.keys())
            raise ValueError(f"Unknown LLM: {llm_name}. Available: {available}")

        self.llm_config = LLM_CONFIGS[llm_name]

        # Initialize components (lazy loading)
        self._model = None
        self._tokenizer = None
        self._watermark = None
        self._logits_processor = None

        logger.info(
            f"Initialized WatermarkGenerator: llm={llm_name}, "
            f"gamma={gamma}, delta={delta}"
        )

    @property
    def tokenizer(self) -> AutoTokenizer:
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            logger.info(f"Loading tokenizer: {self.llm_config['tokenizer_id']}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.llm_config["tokenizer_id"],
                trust_remote_code=self.llm_config["trust_remote_code"],
                cache_dir=self.cache_dir
            )
            # Set pad token if not set
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    @property
    def model(self) -> AutoModelForCausalLM:
        """Lazy load model."""
        if self._model is None:
            logger.info(f"Loading model: {self.llm_config['model_id']}")
            self._model = AutoModelForCausalLM.from_pretrained(
                self.llm_config["model_id"],
                torch_dtype=self.llm_config["torch_dtype"],
                device_map="auto",
                trust_remote_code=self.llm_config["trust_remote_code"],
                cache_dir=self.cache_dir
            )
            self._model.eval()
        return self._model

    @property
    def watermark(self) -> GreenlistWatermark:
        """Get watermark instance."""
        if self._watermark is None:
            self._watermark = GreenlistWatermark(
                gamma=self.gamma,
                delta=self.delta,
                hash_key=self.hash_key,
                device=self.device
            )
        return self._watermark

    @property
    def logits_processor(self) -> WatermarkLogitsProcessor:
        """Get logits processor."""
        if self._logits_processor is None:
            self._logits_processor = WatermarkLogitsProcessor(
                self.watermark, self.tokenizer
            )
        return self._logits_processor

    def generate(
            self,
            prompts: Union[str, List[str]],
            max_new_tokens: int = 1500,
            temperature: float = 1.0,
            top_p: float = 0.9,
            top_k: int = 50,
            do_sample: bool = True,
            batch_size: int = 4,
            show_progress: bool = True
    ) -> List[str]:
        """
        Generate watermarked text from prompts.

        Args:
            prompts: Input prompt(s)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling
            batch_size: Batch size for generation
            show_progress: Whether to show progress bar

        Returns:
            List of generated watermarked texts
        """
        # Handle single prompt
        if isinstance(prompts, str):
            prompts = [prompts]

        generated_texts = []

        # Process in batches
        iterator = range(0, len(prompts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating watermarked text")

        for i in iterator:
            batch_prompts = prompts[i:i + batch_size]

            # Tokenize
            inputs = self.tokenizer.to(self.model.device)

            # Generate with watermark
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.pad_token_id,
                    logits_processor=LogitsProcessorList([self.logits_processor])
                )

            # Decode (remove prompt)
            for j, output in enumerate(outputs):
                prompt_length = inputs.input_ids[j].shape[0]
                generated_tokens = output[prompt_length:]
                text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                generated_texts.append(text)

        return generated_texts

    def generate_single(
            self,
            prompt: str,
            max_new_tokens: int = 1500,
            **kwargs
    ) -> str:
        """
        Generate a single watermarked text.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            **kwargs: Additional generation parameters

        Returns:
            Generated watermarked text
        """
        results = self.generate([prompt], max_new_tokens=max_new_tokens, **kwargs)
        return results[0]

    def get_watermark_stats(self, text: str) -> Dict[str, Any]:
        """
        Get watermark statistics for a text.

        Args:
            text: Text to analyze

        Returns:
            Dictionary with watermark statistics
        """
        # Tokenize
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        vocab_size = self.tokenizer.vocab_size

        # Get binary sequence
        binary_seq = self.watermark.get_binary_sequence(tokens, vocab_size)

        # Compute statistics
        green_count = sum(binary_seq)
        total_count = len(binary_seq)
        green_ratio = green_count / total_count if total_count > 0 else 0
        z_score = self.watermark.compute_z_score(green_count, total_count)

        return {
            "total_tokens": total_count,
            "green_tokens": green_count,
            "green_ratio": green_ratio,
            "z_score": z_score,
            "binary_sequence": binary_seq
        }


# =============================================================================
# Convenience Functions
# =============================================================================

def generate_watermarked_text(
        prompts: Union[str, List[str]],
        llm_name: str = "llama-3-8b",
        gamma: float = 0.25,
        delta: float = 1.5,
        max_new_tokens: int = 1500,
        **kwargs
) -> List[str]:
    """
    Convenience function to generate watermarked text.

    Args:
        prompts: Input prompt(s)
        llm_name: Name of LLM to use
        gamma: Greenlist proportion
        delta: Logit bias
        max_new_tokens: Maximum tokens to generate
        **kwargs: Additional generation parameters

    Returns:
        List of generated watermarked texts
    """
    generator = WatermarkGenerator(
        llm_name=llm_name,
        gamma=gamma,
        delta=delta
    )
    return generator.generate(prompts, max_new_tokens=max_new_tokens, **kwargs)


def get_available_llms() -> List[str]:
    """Get list of available LLMs for watermarking."""
    return list(LLM_CONFIGS.keys())
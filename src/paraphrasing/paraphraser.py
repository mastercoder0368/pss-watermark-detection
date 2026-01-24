"""
Multimodel paraphraser for watermark robustness testing.

This module provides paraphrasing capabilities using various instruction-tuned
LLMs for testing watermark robustness under paraphrasing attacks.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from .prompts import get_prompt_template, format_prompt, get_stop_tokens

logger = logging.getLogger(__name__)

# =============================================================================
# Paraphraser Configuration
# =============================================================================

PARAPHRASER_CONFIGS = {
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "tokenizer_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "torch_dtype": torch.float16,
        "trust_remote_code": False,
    },
    "qwen2-7b": {
        "model_id": "Qwen/Qwen2-7B-Instruct",
        "tokenizer_id": "Qwen/Qwen2-7B-Instruct",
        "torch_dtype": torch.float16,
        "trust_remote_code": True,
    },
    "gemma-7b": {
        "model_id": "google/gemma-7b-it",
        "tokenizer_id": "google/gemma-7b-it",
        "torch_dtype": torch.float16,
        "trust_remote_code": False,
    },
}


# =============================================================================
# Paraphraser Class
# =============================================================================

class Paraphraser:
    """
    Multi-model paraphraser with iterative support.

    This class provides paraphrasing capabilities using various LLMs
    and supports iterative paraphrasing for watermark robustness testing.

    Attributes:
        model_name: Name of the paraphrasing model
        max_iterations: Maximum paraphrasing iterations (D1-D8)

    Example:
        >>> paraphraser = Paraphraser(model_name="mistral-7b")
        >>> results = paraphraser.paraphrase_iterative(texts, iterations=8)
    """

    def __init__(
            self,
            model_name: str = "mistral-7b",
            device: str = "cuda",
            cache_dir: Optional[str] = None,
            length_tolerance: float = 0.2
    ):
        """
        Initialize the paraphraser.

        Args:
            model_name: Name of paraphraser (mistral-7b, qwen2-7b, gemma-7b)
            device: Device to use (cuda, cpu)
            cache_dir: Directory to cache model weights
            length_tolerance: Allowed deviation from original length (0.2 = 20%)
        """
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        self.length_tolerance = length_tolerance

        # Get model config
        if model_name not in PARAPHRASER_CONFIGS:
            available = list(PARAPHRASER_CONFIGS.keys())
            raise ValueError(
                f"Unknown paraphraser: {model_name}. Available: {available}"
            )

        self.config = PARAPHRASER_CONFIGS[model_name]

        # Initialize components (lazy loading)
        self._model = None
        self._tokenizer = None

        logger.info(f"Initialized Paraphraser: model={model_name}")

    @property
    def tokenizer(self) -> AutoTokenizer:
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            logger.info(f"Loading tokenizer: {self.config['tokenizer_id']}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config["tokenizer_id"],
                trust_remote_code=self.config["trust_remote_code"],
                cache_dir=self.cache_dir
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    @property
    def model(self) -> AutoModelForCausalLM:
        """Lazy load model."""
        if self._model is None:
            logger.info(f"Loading model: {self.config['model_id']}")
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config["model_id"],
                torch_dtype=self.config["torch_dtype"],
                device_map="auto",
                trust_remote_code=self.config["trust_remote_code"],
                cache_dir=self.cache_dir
            )
            self._model.eval()
        return self._model

    def _clean_output(self, text: str) -> str:
        """
        Clean model output by removing artifacts.

        Args:
            text: Raw model output

        Returns:
            Cleaned text
        """
        # Remove common artifacts
        stop_tokens = get_stop_tokens(self.model_name)
        for token in stop_tokens:
            if token in text:
                text = text.split(token)[0]

        # Remove any instruction remnants
        patterns = [
            r"^(Paraphrased text:|Here's the paraphrased text:|Here is the paraphrased text:)\s*",
            r"^(Output:|Result:)\s*",
            r"\n(Note:|Explanation:).*$",
        ]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.MULTILINE)

        return text.strip()

    def _check_length(self, original: str, paraphrased: str) -> bool:
        """
        Check if paraphrased text is within length tolerance.

        Args:
            original: Original text
            paraphrased: Paraphrased text

        Returns:
            True if length is acceptable, False otherwise
        """
        orig_len = len(original)
        para_len = len(paraphrased)

        min_len = orig_len * (1 - self.length_tolerance)
        max_len = orig_len * (1 + self.length_tolerance)

        return min_len <= para_len <= max_len

    def paraphrase(
            self,
            text: str,
            max_new_tokens: int = 2000,
            temperature: float = 0.7,
            top_p: float = 0.9,
            max_retries: int = 3
    ) -> str:
        """
        Paraphrase a single text.

        Args:
            text: Text to paraphrase
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            max_retries: Maximum retries for length validation

        Returns:
            Paraphrased text
        """
        prompt = format_prompt(text, self.model_name)

        for attempt in range(max_retries):
            # Tokenize
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=4096
            ).to(self.model.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            # Decode (remove prompt)
            prompt_length = inputs.input_ids.shape[1]
            generated_tokens = outputs[0][prompt_length:]
            paraphrased = self.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )

            # Clean output
            paraphrased = self._clean_output(paraphrased)

            # Check length
            if self._check_length(text, paraphrased):
                return paraphrased

            # Adjust temperature for retry
            temperature = min(temperature + 0.1, 1.0)
            logger.debug(
                f"Length check failed, retrying with temperature={temperature}"
            )

        # Return last attempt even if length check failed
        logger.warning("Length validation failed after max retries")
        return paraphrased

    def paraphrase_batch(
            self,
            texts: List[str],
            batch_size: int = 4,
            show_progress: bool = True,
            **kwargs
    ) -> List[str]:
        """
        Paraphrase multiple texts.

        Args:
            texts: List of texts to paraphrase
            batch_size: Batch size (currently processes one at a time due to variable lengths)
            show_progress: Whether to show progress bar
            **kwargs: Additional arguments passed to paraphrase()

        Returns:
            List of paraphrased texts
        """
        paraphrased_texts = []

        iterator = texts
        if show_progress:
            iterator = tqdm(texts, desc=f"Paraphrasing with {self.model_name}")

        for text in iterator:
            paraphrased = self.paraphrase(text, **kwargs)
            paraphrased_texts.append(paraphrased)

        return paraphrased_texts

    def paraphrase_iterative(
            self,
            texts: List[str],
            iterations: int = 8,
            save_intermediate: bool = True,
            output_dir: Optional[str] = None,
            show_progress: bool = True,
            **kwargs
    ) -> Dict[int, List[str]]:
        """
        Perform iterative paraphrasing (D1 through D{iterations}).

        Args:
            texts: Original texts (D0)
            iterations: Number of paraphrasing iterations
            save_intermediate: Whether to save intermediate results
            output_dir: Directory to save intermediate results
            show_progress: Whether to show progress bar
            **kwargs: Additional arguments passed to paraphrase()

        Returns:
            Dictionary mapping depth -> list of texts
            {0: original, 1: D1, 2: D2, ..., iterations: D{iterations}}
        """
        results = {0: texts}  # D0 is original
        current_texts = texts

        for depth in range(1, iterations + 1):
            logger.info(f"Paraphrasing iteration D{depth}")

            paraphrased = self.paraphrase_batch(
                current_texts,
                show_progress=show_progress,
                **kwargs
            )

            results[depth] = paraphrased
            current_texts = paraphrased

            # Save intermediate results
            if save_intermediate and output_dir:
                import pandas as pd
                output_path = Path(output_dir) / f"P{depth}.csv"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"text": paraphrased}).to_csv(output_path, index=False)
                logger.info(f"Saved D{depth} to {output_path}")

        return results


# =============================================================================
# Mixed Paraphraser (for realistic attack scenarios)
# =============================================================================

class MixedParaphraser:
    """
    Paraphraser that alternates between multiple models.

    This simulates realistic attack scenarios where an attacker
    might use different paraphrasing tools.
    """

    def __init__(
            self,
            model_names: List[str] = ["mistral-7b", "qwen2-7b"],
            **kwargs
    ):
        """
        Initialize mixed paraphraser.

        Args:
            model_names: List of paraphraser names to alternate between
            **kwargs: Arguments passed to individual Paraphraser instances
        """
        self.model_names = model_names
        self.paraphrasers = {
            name: Paraphraser(model_name=name, **kwargs)
            for name in model_names
        }

        logger.info(f"Initialized MixedParaphraser with models: {model_names}")

    def paraphrase_iterative(
            self,
            texts: List[str],
            iterations: int = 8,
            **kwargs
    ) -> Dict[int, List[str]]:
        """
        Perform iterative paraphrasing with alternating models.

        Args:
            texts: Original texts
            iterations: Number of iterations
            **kwargs: Additional arguments

        Returns:
            Dictionary mapping depth -> list of texts
        """
        results = {0: texts}
        current_texts = texts

        for depth in range(1, iterations + 1):
            # Alternate between models
            model_name = self.model_names[(depth - 1) % len(self.model_names)]
            paraphraser = self.paraphrasers[model_name]

            logger.info(f"D{depth}: Using {model_name}")

            paraphrased = paraphraser.paraphrase_batch(
                current_texts,
                **kwargs
            )

            results[depth] = paraphrased
            current_texts = paraphrased

        return results


# =============================================================================
# Convenience Functions
# =============================================================================

def paraphrase_text(
        text: str,
        model_name: str = "mistral-7b",
        **kwargs
) -> str:
    """
    Convenience function to paraphrase a single text.

    Args:
        text: Text to paraphrase
        model_name: Paraphraser model name
        **kwargs: Additional arguments

    Returns:
        Paraphrased text
    """
    paraphraser = Paraphraser(model_name=model_name)
    return paraphraser.paraphrase(text, **kwargs)


def paraphrase_texts(
        texts: List[str],
        model_name: str = "mistral-7b",
        iterations: int = 1,
        **kwargs
) -> Union[List[str], Dict[int, List[str]]]:
    """
    Convenience function to paraphrase multiple texts.

    Args:
        texts: Texts to paraphrase
        model_name: Paraphraser model name
        iterations: Number of iterations (1 for single pass)
        **kwargs: Additional arguments

    Returns:
        If iterations=1: List of paraphrased texts
        If iterations>1: Dict mapping depth -> texts
    """
    paraphraser = Paraphraser(model_name=model_name)

    if iterations == 1:
        return paraphraser.paraphrase_batch(texts, **kwargs)
    else:
        return paraphraser.paraphrase_iterative(texts, iterations=iterations, **kwargs)


def get_available_paraphrasers() -> List[str]:
    """Get list of available paraphraser models."""
    return list(PARAPHRASER_CONFIGS.keys())
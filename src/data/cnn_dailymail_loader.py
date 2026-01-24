# =============================================================================
# CNN/DailyMail Dataset Loader
# =============================================================================
# Loader for the CNN/DailyMail summarization dataset.
# =============================================================================

"""
CNN/DailyMail dataset loader for watermark detection experiments.

The CNN/DailyMail dataset contains news articles and their summaries.
We use the article text (not summaries) for watermark detection.
"""

import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

import numpy as np
from datasets import load_dataset as hf_load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

from .dataset_utils import (
    DatasetFactory,
    truncate_to_tokens,
    clean_text,
    get_token_count,
    sample_texts,
    save_texts_to_csv,
)

logger = logging.getLogger(__name__)


class CNNDailyMailLoader:
    """
    Loader for CNN/DailyMail dataset.

    The CNN/DailyMail dataset is a collection of news articles paired with
    multi-sentence summaries. For watermark detection, we use the full
    article text as input.

    Attributes:
        cache_dir: Directory to cache downloaded data
        tokenizer_name: Name of tokenizer for token counting
        version: Dataset version (default: "3.0.0")

    Example:
        >>> loader = CNNDailyMailLoader(cache_dir="data/cnn_dailymail")
        >>> texts = loader.load(num_samples=1000, token_length=1500)
        >>> print(f"Loaded {len(texts)} articles")
    """

    def __init__(
            self,
            cache_dir: str = "data/cnn_dailymail",
            tokenizer_name: str = "meta-llama/Meta-Llama-3-8B",
            version: str = "3.0.0"
    ):
        """
        Initialize the CNN/DailyMail loader.

        Args:
            cache_dir: Directory to cache downloaded data
            tokenizer_name: HuggingFace tokenizer for token counting
            version: Dataset version
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer_name = tokenizer_name
        self.version = version
        self._tokenizer = None

    @property
    def tokenizer(self) -> AutoTokenizer:
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            logger.info(f"Loading tokenizer: {self.tokenizer_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_name,
                trust_remote_code=True
            )
        return self._tokenizer

    def load(
            self,
            num_samples: int = 1000,
            token_length: int = 1500,
            min_length: int = 300,
            split: str = "train",
            seed: int = 42
    ) -> List[str]:
        """
        Load and preprocess CNN/DailyMail articles.

        Args:
            num_samples: Number of articles to load
            token_length: Target token length per article
            min_length: Minimum token length (articles shorter than this are filtered)
            split: Dataset split (train, validation, test)
            seed: Random seed for sampling

        Returns:
            List of preprocessed article texts
        """
        logger.info(f"Loading CNN/DailyMail dataset (version {self.version})")

        # Load dataset from HuggingFace
        dataset = hf_load_dataset(
            "cnn_dailymail",
            self.version,
            split=split,
            cache_dir=self.cache_dir / "raw"
        )

        logger.info(f"Dataset loaded: {len(dataset)} articles in {split} split")

        # Process articles
        processed_texts = []

        for item in tqdm(dataset, desc="Processing articles"):
            # Get article text
            text = item["article"]

            # Clean text
            text = clean_text(text)

            # Skip empty texts
            if not text or len(text) < 100:
                continue

            # Check minimum token length
            token_count = get_token_count(text, self.tokenizer)
            if token_count < min_length:
                continue

            # Truncate to target length
            text = truncate_to_tokens(text, self.tokenizer, token_length)

            processed_texts.append(text)

            # Early stopping if we have enough candidates
            if len(processed_texts) >= num_samples * 2:
                break

        logger.info(f"Processed {len(processed_texts)} articles meeting criteria")

        # Sample required number
        if len(processed_texts) > num_samples:
            processed_texts = sample_texts(processed_texts, num_samples, seed)

        logger.info(f"Final dataset: {len(processed_texts)} articles")

        return processed_texts

    def load_and_save(
            self,
            output_path: str,
            num_samples: int = 1000,
            token_length: int = 1500,
            **kwargs
    ) -> List[str]:
        """
        Load dataset and save to CSV.

        Args:
            output_path: Path to save CSV file
            num_samples: Number of samples to load
            token_length: Target token length
            **kwargs: Additional arguments passed to load()

        Returns:
            List of loaded texts
        """
        texts = self.load(
            num_samples=num_samples,
            token_length=token_length,
            **kwargs
        )

        save_texts_to_csv(texts, output_path)

        return texts

    def get_statistics(self, texts: List[str]) -> Dict[str, Any]:
        """
        Compute statistics for loaded texts.

        Args:
            texts: List of text strings

        Returns:
            Dictionary of statistics
        """
        token_counts = [get_token_count(t, self.tokenizer) for t in texts]
        char_counts = [len(t) for t in texts]

        return {
            "num_texts": len(texts),
            "avg_tokens": np.mean(token_counts),
            "std_tokens": np.std(token_counts),
            "min_tokens": np.min(token_counts),
            "max_tokens": np.max(token_counts),
            "avg_chars": np.mean(char_counts),
            "std_chars": np.std(char_counts),
        }


# Register with factory
DatasetFactory.register("cnn_dailymail", CNNDailyMailLoader)
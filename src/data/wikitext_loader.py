# =============================================================================
# WikiText Dataset Loader
# =============================================================================
# Loader for the WikiText language modeling dataset.
# =============================================================================

"""
WikiText dataset loader for watermark detection experiments.

The WikiText dataset contains Wikipedia articles with proper punctuation
and is commonly used for language modeling benchmarks.
"""

import logging
import re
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


class WikiTextLoader:
    """
    Loader for WikiText dataset.

    The WikiText dataset is extracted from Wikipedia articles and is
    commonly used for language modeling. We use WikiText-103 which
    contains longer documents suitable for watermark detection.

    Attributes:
        cache_dir: Directory to cache downloaded data
        tokenizer_name: Name of tokenizer for token counting
        version: Dataset version (default: "wikitext-103-raw-v1")

    Example:
        >>> loader = WikiTextLoader(cache_dir="data/wikitext")
        >>> texts = loader.load(num_samples=1000, token_length=1500)
        >>> print(f"Loaded {len(texts)} documents")
    """

    def __init__(
            self,
            cache_dir: str = "data/wikitext",
            tokenizer_name: str = "meta-llama/Meta-Llama-3-8B",
            version: str = "wikitext-103-raw-v1"
    ):
        """
        Initialize the WikiText loader.

        Args:
            cache_dir: Directory to cache downloaded data
            tokenizer_name: HuggingFace tokenizer for token counting
            version: Dataset version (wikitext-103-raw-v1, wikitext-2-raw-v1)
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

    def _is_header(self, line: str) -> bool:
        """Check if a line is a Wikipedia section header."""
        # Headers in WikiText are marked with = signs
        stripped = line.strip()
        return (
                stripped.startswith("=") and
                stripped.endswith("=") and
                len(stripped) > 2
        )

    def _extract_articles(self, dataset) -> List[str]:
        """
        Extract individual articles from WikiText.

        WikiText is stored as a continuous stream of text. This method
        separates it into individual articles based on headers.

        Args:
            dataset: HuggingFace dataset

        Returns:
            List of article texts
        """
        articles = []
        current_article = []

        for item in tqdm(dataset, desc="Extracting articles"):
            text = item["text"]

            # Skip empty lines
            if not text.strip():
                continue

            # Check for article title (= Title =)
            if re.match(r"^= [^=]+ =$", text.strip()):
                # Save previous article if exists
                if current_article:
                    article_text = " ".join(current_article)
                    if len(article_text) > 500:  # Minimum character length
                        articles.append(article_text)
                # Start new article
                current_article = []
            else:
                # Skip section headers within articles
                if not self._is_header(text):
                    current_article.append(text.strip())

        # Don't forget the last article
        if current_article:
            article_text = " ".join(current_article)
            if len(article_text) > 500:
                articles.append(article_text)

        return articles

    def load(
            self,
            num_samples: int = 1000,
            token_length: int = 1500,
            min_length: int = 300,
            split: str = "train",
            seed: int = 42
    ) -> List[str]:
        """
        Load and preprocess WikiText documents.

        Args:
            num_samples: Number of documents to load
            token_length: Target token length per document
            min_length: Minimum token length (documents shorter than this are filtered)
            split: Dataset split (train, validation, test)
            seed: Random seed for sampling

        Returns:
            List of preprocessed document texts
        """
        logger.info(f"Loading WikiText dataset (version {self.version})")

        # Load dataset from HuggingFace
        dataset = hf_load_dataset(
            "wikitext",
            self.version,
            split=split,
            cache_dir=self.cache_dir / "raw"
        )

        logger.info(f"Dataset loaded: {len(dataset)} lines in {split} split")

        # Extract individual articles
        articles = self._extract_articles(dataset)
        logger.info(f"Extracted {len(articles)} articles")

        # Process articles
        processed_texts = []

        for text in tqdm(articles, desc="Processing articles"):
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

        logger.info(f"Processed {len(processed_texts)} articles meeting criteria")

        # Sample required number
        if len(processed_texts) > num_samples:
            processed_texts = sample_texts(processed_texts, num_samples, seed)
        elif len(processed_texts) < num_samples:
            logger.warning(
                f"Only {len(processed_texts)} articles available, "
                f"requested {num_samples}"
            )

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
DatasetFactory.register("wikitext", WikiTextLoader)
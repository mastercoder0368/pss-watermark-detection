"""
PG-19 dataset loader for watermark detection experiments.

The PG-19 dataset contains full-text books from Project Gutenberg,
filtered to those published before 1919. It provides long-form,
high-quality text suitable for watermark detection experiments.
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


class PG19Loader:
    """
    Loader for PG-19 (Project Gutenberg) dataset.

    The PG-19 dataset contains full texts of books from Project Gutenberg,
    published before 1919. These are long-form texts suitable for
    watermark detection experiments.

    Attributes:
        cache_dir: Directory to cache downloaded data
        tokenizer_name: Name of tokenizer for token counting

    Example:
        >>> loader = PG19Loader(cache_dir="data/pg19")
        >>> texts = loader.load(num_samples=1000, token_length=1500)
        >>> print(f"Loaded {len(texts)} text samples")
    """

    def __init__(
        self,
        cache_dir: str = "data/pg19",
        tokenizer_name: str = "meta-llama/Meta-Llama-3-8B"
    ):
        """
        Initialize the PG-19 loader.

        Args:
            cache_dir: Directory to cache downloaded data
            tokenizer_name: HuggingFace tokenizer for token counting
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer_name = tokenizer_name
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

    def _extract_passages(
        self,
        book_text: str,
        passage_length: int = 1500,
        min_length: int = 300
    ) -> List[str]:
        """
        Extract passages of target length from a book.

        Args:
            book_text: Full text of the book
            passage_length: Target token length for passages
            min_length: Minimum token length for a passage

        Returns:
            List of extracted passages
        """
        passages = []

        # Clean the text
        book_text = clean_text(book_text)

        # Tokenize the full book
        tokens = self.tokenizer.encode(book_text, add_special_tokens=False)

        # Extract non-overlapping passages
        for start in range(0, len(tokens) - min_length, passage_length):
            end = min(start + passage_length, len(tokens))
            passage_tokens = tokens[start:end]

            # Decode passage
            passage = self.tokenizer.decode(passage_tokens, skip_special_tokens=True)
            passage = clean_text(passage)

            # Skip if too short after cleaning
            if get_token_count(passage, self.tokenizer) >= min_length:
                passages.append(passage)

        return passages

    def load(
        self,
        num_samples: int = 1000,
        token_length: int = 1500,
        min_length: int = 300,
        split: str = "train",
        seed: int = 42
    ) -> List[str]:
        """
        Load and preprocess PG-19 text passages.

        Args:
            num_samples: Number of passages to load
            token_length: Target token length per passage
            min_length: Minimum token length (passages shorter are filtered)
            split: Dataset split (train, validation, test)
            seed: Random seed for sampling

        Returns:
            List of preprocessed text passages
        """
        logger.info("Loading PG-19 dataset from DeepMind")

        # Load dataset from HuggingFace
        dataset = hf_load_dataset(
            "deepmind/pg19",
            split=split,
            cache_dir=self.cache_dir / "raw",
            trust_remote_code=True
        )

        logger.info(f"Dataset loaded: {len(dataset)} books in {split} split")

        # Extract passages from books
        all_passages = []

        for item in tqdm(dataset, desc="Processing books"):
            book_text = item["text"]

            # Skip short books
            if len(book_text) < 10000:  # Minimum character length
                continue

            # Extract passages from this book
            passages = self._extract_passages(
                book_text,
                passage_length=token_length,
                min_length=min_length
            )

            all_passages.extend(passages)

            # Early stopping if we have enough
            if len(all_passages) >= num_samples * 3:
                break

        logger.info(f"Extracted {len(all_passages)} passages from books")

        # Sample required number
        if len(all_passages) > num_samples:
            all_passages = sample_texts(all_passages, num_samples, seed)
        elif len(all_passages) < num_samples:
            logger.warning(
                f"Only {len(all_passages)} passages available, "
                f"requested {num_samples}"
            )

        # Final truncation to exact length
        final_passages = []
        for passage in all_passages:
            passage = truncate_to_tokens(passage, self.tokenizer, token_length)
            final_passages.append(passage)

        logger.info(f"Final dataset: {len(final_passages)} passages")

        return final_passages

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
DatasetFactory.register("pg19", PG19Loader)
"""
Common utilities for dataset loading and preprocessing.
"""

import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


class DatasetFactory:
    """
    Factory class for creating dataset loaders.

    Provides a unified interface for loading different datasets
    used in watermark detection experiments.

    Example:
        >>> factory = DatasetFactory()
        >>> loader = factory.get_loader("pg19")
        >>> texts = loader.load(num_samples=1000, token_length=1500)
    """

    _loaders = {}

    @classmethod
    def register(cls, name: str, loader_class):
        """Register a dataset loader class."""
        cls._loaders[name.lower()] = loader_class

    @classmethod
    def get_loader(cls, name: str, **kwargs):
        """
        Get a dataset loader by name.

        Args:
            name: Dataset name (pg19, cnn_dailymail, wikitext)
            **kwargs: Additional arguments passed to loader constructor

        Returns:
            Dataset loader instance

        Raises:
            ValueError: If dataset name is not recognized
        """
        name = name.lower()
        if name not in cls._loaders:
            available = list(cls._loaders.keys())
            raise ValueError(f"Unknown dataset: {name}. Available: {available}")
        return cls._loaders[name](**kwargs)

    @classmethod
    def available_datasets(cls) -> List[str]:
        """Return list of available dataset names."""
        return list(cls._loaders.keys())


def get_dataset(name: str, **kwargs):
    """
    Convenience function to get a dataset loader.

    Args:
        name: Dataset name (pg19, cnn_dailymail, wikitext)
        **kwargs: Additional arguments passed to loader

    Returns:
        Dataset loader instance
    """
    return DatasetFactory.get_loader(name, **kwargs)


def load_dataset(
        name: str,
        num_samples: int = 1000,
        token_length: int = 1500,
        **kwargs
) -> List[str]:
    """
    Load and preprocess a dataset.

    Args:
        name: Dataset name
        num_samples: Number of samples to load
        token_length: Target token length per sample
        **kwargs: Additional arguments passed to loader

    Returns:
        List of preprocessed text strings
    """
    loader = get_dataset(name, **kwargs)
    return loader.load(num_samples=num_samples, token_length=token_length)


def truncate_to_tokens(
        text: str,
        tokenizer: AutoTokenizer,
        max_tokens: int,
        add_special_tokens: bool = False
) -> str:
    """
    Truncate text to a maximum number of tokens.

    Args:
        text: Input text string
        tokenizer: HuggingFace tokenizer
        max_tokens: Maximum number of tokens
        add_special_tokens: Whether to add special tokens during tokenization

    Returns:
        Truncated text string
    """
    # Tokenize
    tokens = tokenizer.encode(
        text,
        add_special_tokens=add_special_tokens,
        truncation=False
    )

    # Truncate if necessary
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]

    # Decode back to text
    truncated_text = tokenizer.decode(tokens, skip_special_tokens=True)

    return truncated_text


def pad_to_tokens(
        text: str,
        tokenizer: AutoTokenizer,
        min_tokens: int,
        pad_token: str = " "
) -> Optional[str]:
    """
    Check if text meets minimum token length.

    Args:
        text: Input text string
        tokenizer: HuggingFace tokenizer
        min_tokens: Minimum number of tokens required
        pad_token: Token to use for padding (not used, returns None if too short)

    Returns:
        Original text if long enough, None otherwise
    """
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) >= min_tokens:
        return text
    return None


def sample_texts(
        texts: List[str],
        num_samples: int,
        seed: int = 42
) -> List[str]:
    """
    Randomly sample texts from a list.

    Args:
        texts: List of text strings
        num_samples: Number of samples to select
        seed: Random seed for reproducibility

    Returns:
        List of sampled texts
    """
    np.random.seed(seed)

    if len(texts) <= num_samples:
        logger.warning(
            f"Requested {num_samples} samples but only {len(texts)} available. "
            f"Returning all available texts."
        )
        return texts

    indices = np.random.choice(len(texts), size=num_samples, replace=False)
    return [texts[i] for i in indices]


def clean_text(text: str) -> str:
    """
    Clean and normalize text.

    Args:
        text: Input text string

    Returns:
        Cleaned text string
    """
    # Remove excessive whitespace
    text = " ".join(text.split())

    # Remove control characters (except newlines)
    text = "".join(char for char in text if char.isprintable() or char == "\n")

    # Normalize newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove excessive newlines (more than 2 consecutive)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")

    return text.strip()


def get_token_count(text: str, tokenizer: AutoTokenizer) -> int:
    """
    Get the number of tokens in a text.

    Args:
        text: Input text string
        tokenizer: HuggingFace tokenizer

    Returns:
        Number of tokens
    """
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_into_chunks(
        text: str,
        tokenizer: AutoTokenizer,
        chunk_size: int,
        overlap: int = 0
) -> List[str]:
    """
    Split text into chunks of approximately equal token size.

    Args:
        text: Input text string
        tokenizer: HuggingFace tokenizer
        chunk_size: Target number of tokens per chunk
        overlap: Number of overlapping tokens between chunks

    Returns:
        List of text chunks
    """
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []

    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        start = end - overlap

    return chunks


def save_texts_to_csv(
        texts: List[str],
        output_path: Union[str, Path],
        text_column: str = "text",
        id_column: str = "id"
) -> None:
    """
    Save texts to a CSV file.

    Args:
        texts: List of text strings
        output_path: Path to output CSV file
        text_column: Name of the text column
        id_column: Name of the ID column
    """
    import pandas as pd

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        id_column: range(len(texts)),
        text_column: texts
    })

    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(texts)} texts to {output_path}")


def load_texts_from_csv(
        input_path: Union[str, Path],
        text_column: str = "text"
) -> List[str]:
    """
    Load texts from a CSV file.

    Args:
        input_path: Path to input CSV file
        text_column: Name of the text column

    Returns:
        List of text strings
    """
    import pandas as pd

    df = pd.read_csv(input_path)

    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in {input_path}")

    texts = df[text_column].tolist()
    logger.info(f"Loaded {len(texts)} texts from {input_path}")

    return texts
"""
Data loading utilities for PSS Watermark Detection.

This module provides unified interfaces for loading and preprocessing
datasets used in watermark detection experiments.

Classes:
    - PG19Loader: Load and preprocess PG-19 dataset
    - CNNDailyMailLoader: Load and preprocess CNN/DailyMail dataset
    - WikiTextLoader: Load and preprocess WikiText dataset
    - DatasetFactory: Unified factory for creating dataset loaders

Functions:
    - get_dataset: Get dataset by name
    - load_dataset: Load and preprocess a dataset
"""

from .pg19_loader import PG19Loader
from .cnn_dailymail_loader import CNNDailyMailLoader
from .wikitext_loader import WikiTextLoader
from .dataset_utils import (
    DatasetFactory,
    get_dataset,
    load_dataset,
    truncate_to_tokens,
    sample_texts,
)

__all__ = [
    "PG19Loader",
    "CNNDailyMailLoader", 
    "WikiTextLoader",
    "DatasetFactory",
    "get_dataset",
    "load_dataset",
    "truncate_to_tokens",
    "sample_texts",
]
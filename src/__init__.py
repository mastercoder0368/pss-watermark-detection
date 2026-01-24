# =============================================================================
# PSS Watermark Detection
# =============================================================================
# Official implementation of "Stability-Aware Feature Design for Robust
# Watermark Detection in Machine-Generated Text" (ICML 2026)
# =============================================================================

"""
PSS Watermark Detection Package

This package provides tools for detecting watermarks in AI-generated text
using the Pattern Stability Score (PSS) method.

Modules:
    - data: Dataset loaders for PG-19, CNN/DailyMail, WikiText
    - watermarking: Watermark generation using greenlist method
    - paraphrasing: Text paraphrasing with multiple LLMs
    - detection: Watermark detection and binary sequence extraction
    - pss: PSS feature extraction and classification
    - baselines: Deep learning baseline methods
    - evaluation: Metrics and cross-domain evaluation
    - utils: Helper functions and utilities
"""

__version__ = "1.0.0"

from . import data
from . import watermarking
from . import paraphrasing
from . import detection
from . import pss
from . import baselines
from . import evaluation
from . import utils
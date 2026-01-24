"""
Watermarking utilities for PSS Watermark Detection.

This module implements the greenlist watermarking scheme from
Kirchenbauer et al. (2023) with support for multiple LLMs.

Classes:
    - GreenlistWatermark: Core watermarking logic
    - WatermarkGenerator: High-level generator with multi-LLM support

Functions:
    - generate_watermarked_text: Generate watermarked text from prompt
    - get_greenlist: Get greenlist for a given context
"""

from .greenlist import GreenlistWatermark, get_greenlist
from .watermark_generator import WatermarkGenerator, generate_watermarked_text

__all__ = [
    "GreenlistWatermark",
    "WatermarkGenerator",
    "generate_watermarked_text",
    "get_greenlist",
]
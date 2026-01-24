"""
Detection utilities for PSS Watermark Detection.

This module provides watermark detection functionality, including
binary sequence extraction and z-score computation.

Classes:
    - WatermarkDetector: Main detector class
    
Functions:
    - detect_watermark: Detect watermark in text
    - extract_binary_sequence: Extract green/red token sequence
    - compute_z_score: Compute z-score statistic
"""

from .detector import (
    WatermarkDetector,
    detect_watermark,
    extract_binary_sequence,
    compute_z_score,
)

__all__ = [
    "WatermarkDetector",
    "detect_watermark",
    "extract_binary_sequence",
    "compute_z_score",
]
"""
PSS (Pattern Stability Score) implementation.

This module implements the core PSS method including rolling window
feature extraction, stability score computation, and classification.

Classes:
    - FeatureExtractor: Extract rolling window and static features
    - PSSCalculator: Compute Pattern Stability Scores
    - PSSClassifier: XGBoost classifier for watermark detection
    
Functions:
    - extract_features: Extract features from binary sequences
    - compute_pss: Compute PSS from D-files
    - train_classifier: Train XGBoost classifier
"""

from .features import FeatureExtractor, extract_features
from .pss_score import PSSCalculator, compute_pss
from .classifier import PSSClassifier, train_classifier, evaluate_classifier

__all__ = [
    "FeatureExtractor",
    "PSSCalculator", 
    "PSSClassifier",
    "extract_features",
    "compute_pss",
    "train_classifier",
    "evaluate_classifier",
]
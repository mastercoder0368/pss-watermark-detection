"""
Evaluation utilities for PSS Watermark Detection.

This module provides comprehensive evaluation metrics and tools for
assessing watermark detection performance.

Classes:
    - MetricsCalculator: Compute standard classification metrics
    - CrossDomainEvaluator: Evaluate cross-domain generalization

Functions:
    - compute_metrics: Compute all metrics for predictions
    - compute_tpr_at_fpr: Compute TPR at fixed FPR thresholds
    - evaluate_by_depth: Evaluate performance by paraphrase depth
    - compute_semantic_similarity: Measure semantic preservation
"""

from .metrics import (
    MetricsCalculator,
    compute_metrics,
    compute_tpr_at_fpr,
    evaluate_by_depth,
    compute_semantic_similarity,
)
from .cross_domain import (
    CrossDomainEvaluator,
    evaluate_cross_domain,
    evaluate_universal_classifier,
)

__all__ = [
    "MetricsCalculator",
    "CrossDomainEvaluator",
    "compute_metrics",
    "compute_tpr_at_fpr",
    "evaluate_by_depth",
    "compute_semantic_similarity",
    "evaluate_cross_domain",
    "evaluate_universal_classifier",
]
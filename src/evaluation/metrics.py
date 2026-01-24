"""
Evaluation metrics for watermark detection.

This module provides functions for computing various metrics including:
- Standard classification metrics (accuracy, AUC, precision, recall, F1)
- TPR at fixed FPR thresholds
- Per-depth evaluation
- Semantic similarity preservation
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculator for watermark detection metrics.

    Provides comprehensive evaluation metrics for binary classification
    in the context of watermark detection.

    Example:
        >>> calc = MetricsCalculator()
        >>> metrics = calc.compute_all(y_true, y_pred, y_proba)
    """

    def __init__(
        self,
        fpr_thresholds: List[float] = [0.01, 0.05, 0.10]
    ):
        """
        Initialize metrics calculator.

        Args:
            fpr_thresholds: FPR thresholds for TPR@FPR computation
        """
        self.fpr_thresholds = fpr_thresholds

    def compute_basic_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute basic classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dict with accuracy, precision, recall, F1
        """
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }

    def compute_confusion_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compute confusion matrix derived metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dict with TP, TN, FP, FN, TPR, FPR, TNR, FNR
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        return {
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "tpr": tpr,
            "fpr": fpr,
            "tnr": tnr,
            "fnr": fnr,
        }

    def compute_auc_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute AUC-based metrics.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities

        Returns:
            Dict with ROC-AUC and PR-AUC
        """
        try:
            roc_auc = roc_auc_score(y_true, y_proba)
        except ValueError:
            roc_auc = 0.5  # Default when only one class present

        try:
            pr_auc = average_precision_score(y_true, y_proba)
        except ValueError:
            pr_auc = 0.5

        return {
            "auc": roc_auc,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        }

    def compute_tpr_at_fpr(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        fpr_thresholds: Optional[List[float]] = None
    ) -> Dict[str, float]:
        """
        Compute TPR at fixed FPR thresholds.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            fpr_thresholds: FPR thresholds (uses default if None)

        Returns:
            Dict mapping fpr threshold -> tpr value
        """
        if fpr_thresholds is None:
            fpr_thresholds = self.fpr_thresholds

        fpr, tpr, _ = roc_curve(y_true, y_proba)

        results = {}
        for target_fpr in fpr_thresholds:
            # Find TPR at this FPR
            idx = np.searchsorted(fpr, target_fpr)
            if idx < len(tpr):
                tpr_value = float(tpr[idx])
            else:
                tpr_value = float(tpr[-1])

            results[f"tpr_at_fpr_{target_fpr}"] = tpr_value

        return results

    def compute_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Compute all metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)

        Returns:
            Dict with all metrics
        """
        metrics = {}

        # Basic metrics
        metrics.update(self.compute_basic_metrics(y_true, y_pred))

        # Confusion metrics
        metrics.update(self.compute_confusion_metrics(y_true, y_pred))

        # AUC metrics (if probabilities provided)
        if y_proba is not None:
            metrics.update(self.compute_auc_metrics(y_true, y_proba))
            metrics.update(self.compute_tpr_at_fpr(y_true, y_proba))

        return metrics


def compute_metrics(
    y_true: Union[List, np.ndarray],
    y_pred: Union[List, np.ndarray],
    y_proba: Optional[Union[List, np.ndarray]] = None
) -> Dict[str, Any]:
    """
    Convenience function to compute all metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities

    Returns:
        Dict with all metrics
    """
    calculator = MetricsCalculator()
    return calculator.compute_all(
        np.array(y_true),
        np.array(y_pred),
        np.array(y_proba) if y_proba is not None else None
    )


def compute_tpr_at_fpr(
    y_true: Union[List, np.ndarray],
    y_proba: Union[List, np.ndarray],
    fpr_thresholds: List[float] = [0.01, 0.05, 0.10]
) -> Dict[str, float]:
    """
    Convenience function to compute TPR at fixed FPR.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        fpr_thresholds: FPR thresholds

    Returns:
        Dict mapping threshold -> TPR
    """
    calculator = MetricsCalculator(fpr_thresholds=fpr_thresholds)
    return calculator.compute_tpr_at_fpr(
        np.array(y_true),
        np.array(y_proba),
        fpr_thresholds
    )


def evaluate_by_depth(
    predictions_by_depth: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    metric: str = "accuracy"
) -> Dict[int, float]:
    """
    Evaluate performance at each paraphrase depth.

    Args:
        predictions_by_depth: Dict mapping depth -> (y_true, y_pred, y_proba)
        metric: Metric to compute (accuracy, auc, f1, etc.)

    Returns:
        Dict mapping depth -> metric value
    """
    results = {}
    calculator = MetricsCalculator()

    for depth, (y_true, y_pred, y_proba) in predictions_by_depth.items():
        metrics = calculator.compute_all(y_true, y_pred, y_proba)
        results[depth] = metrics.get(metric, 0.0)

    return results


def compute_semantic_similarity(
    original_texts: List[str],
    paraphrased_texts: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> Dict[str, float]:
    """
    Compute semantic similarity between original and paraphrased texts.

    Uses sentence transformers to measure how well meaning is preserved
    after paraphrasing.

    Args:
        original_texts: Original texts
        paraphrased_texts: Paraphrased texts
        model_name: Sentence transformer model

    Returns:
        Dict with mean, std, min, max similarity scores
    """
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        logger.warning(
            "sentence-transformers not installed. "
            "Install with: pip install sentence-transformers"
        )
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    # Load model
    model = SentenceTransformer(model_name)

    # Compute embeddings
    original_embeddings = model.encode(original_texts)
    paraphrased_embeddings = model.encode(paraphrased_texts)

    # Compute pairwise similarities
    similarities = []
    for orig, para in zip(original_embeddings, paraphrased_embeddings):
        sim = cosine_similarity([orig], [para])[0, 0]
        similarities.append(sim)

    similarities = np.array(similarities)

    return {
        "mean": float(np.mean(similarities)),
        "std": float(np.std(similarities)),
        "min": float(np.min(similarities)),
        "max": float(np.max(similarities)),
        "median": float(np.median(similarities)),
    }


def format_metrics_table(
    metrics: Dict[str, float],
    title: str = "Evaluation Results"
) -> str:
    """
    Format metrics as a nice table string.

    Args:
        metrics: Dict of metric names and values
        title: Table title

    Returns:
        Formatted table string
    """
    lines = [
        f"\n{'='*50}",
        f"{title:^50}",
        f"{'='*50}",
    ]

    for name, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{name:<30} {value:>15.4f}")
        else:
            lines.append(f"{name:<30} {str(value):>15}")

    lines.append(f"{'='*50}\n")

    return "\n".join(lines)
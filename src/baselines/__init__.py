"""
Deep learning baseline methods for watermark detection.

This module provides implementations of baseline methods used for
comparison with the PSS method:
- DeepTextMark: Transformer-based watermark detection
- Binoculars: LLM perplexity-based detection
- RADAR: Robust AI-generated text detection

Classes:
    - BaseDetector: Abstract base class for detectors
    - DeepTextMarkDetector: DeepTextMark implementation
    - BinocularsDetector: Binoculars implementation
    - RADARDetector: RADAR implementation

Functions:
    - get_baseline: Get baseline detector by name
    - evaluate_baselines: Evaluate all baselines on a dataset
"""

from .deeptextmark import DeepTextMarkDetector
from .binoculars import BinocularsDetector
from .radar import RADARDetector

__all__ = [
    "DeepTextMarkDetector",
    "BinocularsDetector",
    "RADARDetector",
    "get_baseline",
    "evaluate_baselines",
]


def get_baseline(name: str, **kwargs):
    """
    Get a baseline detector by name.

    Args:
        name: Baseline name (deeptextmark, binoculars, radar)
        **kwargs: Arguments for the detector

    Returns:
        Detector instance
    """
    detectors = {
        "deeptextmark": DeepTextMarkDetector,
        "binoculars": BinocularsDetector,
        "radar": RADARDetector,
    }

    name = name.lower()
    if name not in detectors:
        available = list(detectors.keys())
        raise ValueError(f"Unknown baseline: {name}. Available: {available}")

    return detectors[name](**kwargs)


def evaluate_baselines(
        texts: list,
        labels: list,
        baselines: list = ["deeptextmark", "binoculars", "radar"],
        **kwargs
) -> dict:
    """
    Evaluate all baselines on a dataset.

    Args:
        texts: List of texts to evaluate
        labels: True labels (0 = human, 1 = AI)
        baselines: List of baseline names to evaluate
        **kwargs: Arguments passed to detectors

    Returns:
        Dict mapping baseline name -> metrics
    """
    from sklearn.metrics import accuracy_score, roc_auc_score

    results = {}

    for name in baselines:
        try:
            detector = get_baseline(name, **kwargs)
            predictions = detector.detect_batch(texts)

            # Extract predictions and scores
            y_pred = [p["is_ai_generated"] for p in predictions]
            y_score = [p.get("score", p["is_ai_generated"]) for p in predictions]

            results[name] = {
                "accuracy": accuracy_score(labels, y_pred),
                "auc": roc_auc_score(labels, y_score),
            }
        except Exception as e:
            results[name] = {"error": str(e)}

    return results
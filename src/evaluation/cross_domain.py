"""
Cross-domain evaluation for watermark detection.

This module provides tools for evaluating:
- Cross-domain generalization (train on one dataset, test on another)
- Universal classifier performance (train on one config, test on many)
- LLM and paraphraser transfer experiments
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .metrics import MetricsCalculator, compute_metrics

logger = logging.getLogger(__name__)


class CrossDomainEvaluator:
    """
    Evaluator for cross-domain experiments.

    Measures how well a classifier trained on one domain generalizes
    to other domains (datasets, LLMs, paraphrasers).

    Attributes:
        metrics_calculator: MetricsCalculator instance

    Example:
        >>> evaluator = CrossDomainEvaluator()
        >>> results = evaluator.evaluate(
        ...     train_features, train_labels,
        ...     test_features, test_labels
        ... )
    """

    def __init__(
            self,
            fpr_thresholds: List[float] = [0.01, 0.05, 0.10]
    ):
        """
        Initialize evaluator.

        Args:
            fpr_thresholds: FPR thresholds for TPR@FPR
        """
        self.metrics_calculator = MetricsCalculator(fpr_thresholds)

    def evaluate(
            self,
            classifier,
            train_features: np.ndarray,
            train_labels: np.ndarray,
            test_features: np.ndarray,
            test_labels: np.ndarray,
            train_name: str = "train",
            test_name: str = "test"
    ) -> Dict[str, Any]:
        """
        Train on one domain, evaluate on another.

        Args:
            classifier: Classifier with fit/predict/predict_proba methods
            train_features: Training features
            train_labels: Training labels
            test_features: Test features
            test_labels: Test labels
            train_name: Name of training domain
            test_name: Name of test domain

        Returns:
            Dict with training and test metrics
        """
        # Train classifier
        classifier.fit(train_features, train_labels)

        # Evaluate on training data
        train_pred = classifier.predict(train_features)
        train_proba = classifier.predict_proba(train_features)[:, 1]
        train_metrics = self.metrics_calculator.compute_all(
            train_labels, train_pred, train_proba
        )

        # Evaluate on test data
        test_pred = classifier.predict(test_features)
        test_proba = classifier.predict_proba(test_features)[:, 1]
        test_metrics = self.metrics_calculator.compute_all(
            test_labels, test_pred, test_proba
        )

        return {
            "train_domain": train_name,
            "test_domain": test_name,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "generalization_gap": {
                "accuracy": train_metrics["accuracy"] - test_metrics["accuracy"],
                "auc": train_metrics["auc"] - test_metrics["auc"],
            }
        }

    def evaluate_all_pairs(
            self,
            classifier_class,
            features_by_domain: Dict[str, Tuple[np.ndarray, np.ndarray]],
            classifier_kwargs: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Evaluate all domain pairs.

        Args:
            classifier_class: Classifier class to instantiate
            features_by_domain: Dict mapping domain name -> (features, labels)
            classifier_kwargs: Arguments for classifier constructor

        Returns:
            DataFrame with results for all train/test pairs
        """
        if classifier_kwargs is None:
            classifier_kwargs = {}

        results = []
        domains = list(features_by_domain.keys())

        for train_domain in domains:
            for test_domain in domains:
                # Create fresh classifier
                classifier = classifier_class(**classifier_kwargs)

                train_features, train_labels = features_by_domain[train_domain]
                test_features, test_labels = features_by_domain[test_domain]

                # Evaluate
                result = self.evaluate(
                    classifier,
                    train_features, train_labels,
                    test_features, test_labels,
                    train_domain, test_domain
                )

                # Flatten for DataFrame
                row = {
                    "train_domain": train_domain,
                    "test_domain": test_domain,
                    "is_same_domain": train_domain == test_domain,
                    "test_accuracy": result["test_metrics"]["accuracy"],
                    "test_auc": result["test_metrics"]["auc"],
                    "test_f1": result["test_metrics"]["f1"],
                    "test_tpr_at_fpr_0.01": result["test_metrics"].get(
                        "tpr_at_fpr_0.01", 0
                    ),
                    "test_tpr_at_fpr_0.05": result["test_metrics"].get(
                        "tpr_at_fpr_0.05", 0
                    ),
                    "generalization_gap_auc": result["generalization_gap"]["auc"],
                }
                results.append(row)

        return pd.DataFrame(results)


def evaluate_cross_domain(
        classifier,
        train_ai_features: np.ndarray,
        train_human_features: np.ndarray,
        test_ai_features: np.ndarray,
        test_human_features: np.ndarray,
        train_name: str = "source",
        test_name: str = "target"
) -> Dict[str, Any]:
    """
    Convenience function for cross-domain evaluation.

    Args:
        classifier: Classifier instance
        train_ai_features: AI features for training
        train_human_features: Human features for training
        test_ai_features: AI features for testing
        test_human_features: Human features for testing
        train_name: Name of source domain
        test_name: Name of target domain

    Returns:
        Evaluation results
    """
    # Prepare data
    train_features = np.vstack([train_ai_features, train_human_features])
    train_labels = np.array(
        [1] * len(train_ai_features) + [0] * len(train_human_features)
    )

    test_features = np.vstack([test_ai_features, test_human_features])
    test_labels = np.array(
        [1] * len(test_ai_features) + [0] * len(test_human_features)
    )

    # Evaluate
    evaluator = CrossDomainEvaluator()
    return evaluator.evaluate(
        classifier,
        train_features, train_labels,
        test_features, test_labels,
        train_name, test_name
    )


def evaluate_universal_classifier(
        classifier,
        train_config: Dict[str, Any],
        test_configs: List[Dict[str, Any]],
        feature_loader_fn,
        n_splits: int = 10,
        random_state: int = 42
) -> Dict[str, Any]:
    """
    Evaluate universal classifier across multiple test configurations.

    The universal classifier is trained on a single configuration and
    tested on multiple configurations to assess generalization.

    Args:
        classifier: Classifier instance (will be cloned for each split)
        train_config: Training configuration dict with keys:
            - llm: LLM name
            - paraphraser: Paraphraser name
            - dataset: Dataset name
            - depths: List of depths to use for training
        test_configs: List of test configurations, each with:
            - name: Config name
            - llm: LLM name
            - paraphraser: Paraphraser name
            - dataset: Dataset name
        feature_loader_fn: Function to load features given config
            Signature: fn(llm, paraphraser, dataset, depths) -> (ai_feat, human_feat)
        n_splits: Number of random train/test splits
        random_state: Base random seed

    Returns:
        Dict with results for each test configuration
    """
    from sklearn.model_selection import train_test_split
    import copy

    # Load training features
    train_ai, train_human = feature_loader_fn(
        train_config["llm"],
        train_config["paraphraser"],
        train_config["dataset"],
        train_config.get("depths", [1, 2, 3])
    )

    train_X = np.vstack([train_ai, train_human])
    train_y = np.array([1] * len(train_ai) + [0] * len(train_human))

    results = {"train_config": train_config, "test_results": {}}

    for test_config in test_configs:
        config_name = test_config["name"]
        logger.info(f"Evaluating on config: {config_name}")

        # Load test features
        test_ai, test_human = feature_loader_fn(
            test_config["llm"],
            test_config["paraphraser"],
            test_config["dataset"],
            list(range(9))  # Test on all depths
        )

        test_X = np.vstack([test_ai, test_human])
        test_y = np.array([1] * len(test_ai) + [0] * len(test_human))

        # Evaluate across splits
        split_results = {
            "accuracy": [],
            "auc": [],
            "f1": [],
            "tpr_at_fpr_0.01": [],
            "tpr_at_fpr_0.05": [],
        }

        for split_idx in range(n_splits):
            # Split training data
            X_train, X_val, y_train, y_val = train_test_split(
                train_X, train_y,
                test_size=0.2,
                stratify=train_y,
                random_state=random_state + split_idx
            )

            # Clone and train classifier
            clf = copy.deepcopy(classifier)
            clf.fit(X_train, y_train)

            # Evaluate on test set
            test_pred = clf.predict(test_X)
            test_proba = clf.predict_proba(test_X)[:, 1]

            metrics = compute_metrics(test_y, test_pred, test_proba)

            for key in split_results:
                if key in metrics:
                    split_results[key].append(metrics[key])

        # Compute mean and std
        results["test_results"][config_name] = {
            "config": test_config,
            "metrics": {
                key: {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values))
                }
                for key, values in split_results.items()
            }
        }

    return results


def create_cross_domain_summary_table(
        results_df: pd.DataFrame,
        metric: str = "test_auc"
) -> pd.DataFrame:
    """
    Create a pivot table summarizing cross-domain results.

    Args:
        results_df: DataFrame from CrossDomainEvaluator.evaluate_all_pairs()
        metric: Metric to summarize

    Returns:
        Pivot table with train domains as rows, test domains as columns
    """
    pivot = results_df.pivot(
        index="train_domain",
        columns="test_domain",
        values=metric
    )

    return pivot


def save_results(
        results: Dict[str, Any],
        output_path: str,
        format: str = "json"
) -> None:
    """
    Save evaluation results to file.

    Args:
        results: Results dictionary
        output_path: Output file path
        format: Output format (json, csv)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        # Convert numpy types for JSON serialization
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=convert)

    elif format == "csv":
        if isinstance(results, pd.DataFrame):
            results.to_csv(output_path, index=False)
        else:
            pd.DataFrame([results]).to_csv(output_path, index=False)

    logger.info(f"Saved results to {output_path}")
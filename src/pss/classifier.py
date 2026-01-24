"""
XGBoost classifier for PSS watermark detection.

This module provides training and evaluation functionality for the
XGBoost classifier used in the PSS method.
"""

import logging
import pickle
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
)
import xgboost as xgb

logger = logging.getLogger(__name__)


class PSSClassifier:
    """
    XGBoost classifier for PSS watermark detection.

    This classifier combines PSS features with static features
    to distinguish AI-generated watermarked text from human text.

    Attributes:
        model: XGBoost classifier instance
        feature_names: Names of input features

    Example:
        >>> classifier = PSSClassifier()
        >>> classifier.fit(X_train, y_train)
        >>> predictions = classifier.predict(X_test)
        >>> metrics = classifier.evaluate(X_test, y_test)
    """

    def __init__(
            self,
            n_estimators: int = 600,
            max_depth: int = 6,
            learning_rate: float = 0.05,
            subsample: float = 0.85,
            colsample_bytree: float = 0.8,
            random_state: int = 42,
            n_jobs: int = -1,
            **kwargs
    ):
        """
        Initialize the classifier.

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of columns
            random_state: Random seed
            n_jobs: Number of parallel jobs
            **kwargs: Additional XGBoost parameters
        """
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "eval_metric": "auc",
            "use_label_encoder": False,
            **kwargs
        }

        self.model = xgb.XGBClassifier(**self.params)
        self.feature_names = None
        self._is_fitted = False

        logger.info(f"Initialized PSSClassifier with params: {self.params}")

    def fit(
            self,
            X: np.ndarray,
            y: np.ndarray,
            feature_names: Optional[List[str]] = None,
            eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            early_stopping_rounds: Optional[int] = None,
            verbose: bool = False
    ) -> "PSSClassifier":
        """
        Train the classifier.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Labels (0 = human, 1 = AI)
            feature_names: Names of features
            eval_set: Validation set for early stopping
            early_stopping_rounds: Rounds for early stopping
            verbose: Whether to print training progress

        Returns:
            Self
        """
        self.feature_names = feature_names

        fit_params = {"verbose": verbose}
        if eval_set is not None:
            fit_params["eval_set"] = [eval_set]
        if early_stopping_rounds is not None:
            fit_params["early_stopping_rounds"] = early_stopping_rounds

        self.model.fit(X, y, **fit_params)
        self._is_fitted = True

        logger.info(f"Trained classifier on {len(X)} samples")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for samples.

        Args:
            X: Feature matrix

        Returns:
            Predicted labels (0 or 1)
        """
        if not self._is_fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            Class probabilities of shape (n_samples, 2)
        """
        if not self._is_fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")
        return self.model.predict_proba(X)

    def evaluate(
            self,
            X: np.ndarray,
            y: np.ndarray,
            return_predictions: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate the classifier.

        Args:
            X: Feature matrix
            y: True labels
            return_predictions: Whether to include predictions in output

        Returns:
            Dictionary with evaluation metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "auc": roc_auc_score(y, y_proba),
            "precision": precision_score(y, y_pred, zero_division=0),
            "recall": recall_score(y, y_pred, zero_division=0),
            "f1": f1_score(y, y_pred, zero_division=0),
        }

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        metrics["true_positives"] = int(tp)
        metrics["true_negatives"] = int(tn)
        metrics["false_positives"] = int(fp)
        metrics["false_negatives"] = int(fn)
        metrics["tpr"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        if return_predictions:
            metrics["predictions"] = y_pred
            metrics["probabilities"] = y_proba

        return metrics

    def compute_tpr_at_fpr(
            self,
            X: np.ndarray,
            y: np.ndarray,
            fpr_thresholds: List[float] = [0.01, 0.05, 0.10]
    ) -> Dict[str, float]:
        """
        Compute TPR at fixed FPR thresholds.

        Args:
            X: Feature matrix
            y: True labels
            fpr_thresholds: FPR thresholds to evaluate

        Returns:
            Dict mapping FPR threshold -> TPR
        """
        y_proba = self.predict_proba(X)[:, 1]
        fpr, tpr, thresholds = roc_curve(y, y_proba)

        results = {}
        for target_fpr in fpr_thresholds:
            # Find TPR at this FPR
            idx = np.searchsorted(fpr, target_fpr)
            if idx < len(tpr):
                results[f"tpr_at_fpr_{target_fpr}"] = float(tpr[idx])
            else:
                results[f"tpr_at_fpr_{target_fpr}"] = float(tpr[-1])

        return results

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores.

        Returns:
            Dict mapping feature name -> importance
        """
        if not self._is_fitted:
            raise RuntimeError("Classifier not fitted. Call fit() first.")

        importance = self.model.feature_importances_

        if self.feature_names is not None:
            return dict(zip(self.feature_names, importance))
        else:
            return {f"feature_{i}": imp for i, imp in enumerate(importance)}

    def save(self, filepath: Union[str, Path]) -> None:
        """
        Save classifier to file.

        Args:
            filepath: Path to save model
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "wb") as f:
            pickle.dump({
                "model": self.model,
                "params": self.params,
                "feature_names": self.feature_names,
                "is_fitted": self._is_fitted,
            }, f)

        logger.info(f"Saved classifier to {filepath}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "PSSClassifier":
        """
        Load classifier from file.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded classifier
        """
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        classifier = cls(**data["params"])
        classifier.model = data["model"]
        classifier.feature_names = data["feature_names"]
        classifier._is_fitted = data["is_fitted"]

        logger.info(f"Loaded classifier from {filepath}")

        return classifier


# =============================================================================
# Training and Evaluation Functions
# =============================================================================

def train_classifier(
        ai_features: np.ndarray,
        human_features: np.ndarray,
        test_size: float = 0.3,
        n_splits: int = 30,
        random_state: int = 42,
        **classifier_kwargs
) -> Tuple[PSSClassifier, Dict[str, Any]]:
    """
    Train classifier with multiple random splits.

    Args:
        ai_features: Features for AI-generated text
        human_features: Features for human text
        test_size: Proportion of data for testing
        n_splits: Number of random splits for mean±std
        random_state: Base random seed
        **classifier_kwargs: Arguments for PSSClassifier

    Returns:
        Tuple of (trained classifier, metrics dict with mean±std)
    """
    # Combine data
    X = np.vstack([ai_features, human_features])
    y = np.array([1] * len(ai_features) + [0] * len(human_features))

    # Collect metrics across splits
    all_metrics = {
        "accuracy": [],
        "auc": [],
        "precision": [],
        "recall": [],
        "f1": [],
    }

    best_classifier = None
    best_auc = 0

    for split_idx in range(n_splits):
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state + split_idx
        )

        # Train classifier
        classifier = PSSClassifier(
            random_state=random_state + split_idx,
            **classifier_kwargs
        )
        classifier.fit(X_train, y_train)

        # Evaluate
        metrics = classifier.evaluate(X_test, y_test)

        for key in all_metrics:
            all_metrics[key].append(metrics[key])

        # Keep best model
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_classifier = classifier

    # Compute mean ± std
    summary_metrics = {}
    for key, values in all_metrics.items():
        summary_metrics[f"{key}_mean"] = np.mean(values)
        summary_metrics[f"{key}_std"] = np.std(values)

    logger.info(
        f"Training complete: AUC = {summary_metrics['auc_mean']:.3f} ± "
        f"{summary_metrics['auc_std']:.3f}"
    )

    return best_classifier, summary_metrics


def evaluate_classifier(
        classifier: PSSClassifier,
        ai_features: np.ndarray,
        human_features: np.ndarray,
        by_depth: bool = False,
        depths: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Evaluate a trained classifier.

    Args:
        classifier: Trained classifier
        ai_features: Features for AI-generated text
        human_features: Features for human text
        by_depth: Whether to evaluate per depth
        depths: List of depths if by_depth=True

    Returns:
        Evaluation metrics
    """
    # Combine data
    X = np.vstack([ai_features, human_features])
    y = np.array([1] * len(ai_features) + [0] * len(human_features))

    # Overall metrics
    metrics = classifier.evaluate(X, y)

    # TPR at fixed FPR
    tpr_metrics = classifier.compute_tpr_at_fpr(X, y)
    metrics.update(tpr_metrics)

    return metrics


def cross_domain_evaluation(
        train_ai_features: np.ndarray,
        train_human_features: np.ndarray,
        test_ai_features: np.ndarray,
        test_human_features: np.ndarray,
        **classifier_kwargs
) -> Dict[str, Any]:
    """
    Evaluate cross-domain generalization.

    Train on one domain, test on another.

    Args:
        train_ai_features: AI features for training
        train_human_features: Human features for training
        test_ai_features: AI features for testing
        test_human_features: Human features for testing
        **classifier_kwargs: Arguments for PSSClassifier

    Returns:
        Evaluation metrics on test domain
    """
    # Prepare training data
    X_train = np.vstack([train_ai_features, train_human_features])
    y_train = np.array([1] * len(train_ai_features) + [0] * len(train_human_features))

    # Prepare test data
    X_test = np.vstack([test_ai_features, test_human_features])
    y_test = np.array([1] * len(test_ai_features) + [0] * len(test_human_features))

    # Train and evaluate
    classifier = PSSClassifier(**classifier_kwargs)
    classifier.fit(X_train, y_train)

    metrics = classifier.evaluate(X_test, y_test)

    # Add TPR at fixed FPR
    tpr_metrics = classifier.compute_tpr_at_fpr(X_test, y_test)
    metrics.update(tpr_metrics)

    return metrics
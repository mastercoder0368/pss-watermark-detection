"""
Classification script for PSS Watermark Detection.

Usage:
    python scripts/run_classification.py --dataset pg19
    python scripts/run_classification.py --by-depth  # Evaluate per depth
    python scripts/run_classification.py --compare-features  # Compare feature sets
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pss import PSSClassifier, FeatureExtractor, PSSCalculator
from src.pss.classifier import train_classifier, evaluate_classifier
from src.evaluation import compute_metrics, compute_tpr_at_fpr
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_features(feature_dir: str) -> tuple:
    """Load pre-extracted features."""
    feature_dir = Path(feature_dir)

    ai_features = np.load(feature_dir / "ai_features.npy")
    human_features = np.load(feature_dir / "human_features.npy")

    logger.info(f"Loaded AI features: {ai_features.shape}")
    logger.info(f"Loaded Human features: {human_features.shape}")

    return ai_features, human_features


def compare_feature_sets(
        ai_features: np.ndarray,
        human_features: np.ndarray,
        output_dir: str,
        dataset_name: str = "pg19",
        n_splits: int = 30
) -> dict:
    """
    Compare different feature sets.

    Feature sets:
    - global_zscore: Global z-score only (1 feature)
    - static_20: All 20 static features
    - pss_only: PSS features only (6 features)
    - pss_static: PSS + static (26 features)

    Args:
        ai_features: Full AI feature matrix (26 features)
        human_features: Full human feature matrix
        output_dir: Output directory
        dataset_name: Dataset name
        n_splits: Number of splits

    Returns:
        Comparison results
    """
    logger.info("Comparing feature sets...")

    # Feature indices
    pss_indices = list(range(6))  # First 6 are PSS
    static_indices = list(range(6, 26))  # Next 20 are static

    feature_sets = {
        "pss_only": pss_indices,
        "static_only": static_indices,
        "pss_static": list(range(26)),  # All features
    }

    results = {}

    for name, indices in feature_sets.items():
        logger.info(f"Evaluating {name} ({len(indices)} features)...")

        ai_subset = ai_features[:, indices]
        human_subset = human_features[:, indices]

        _, metrics = train_classifier(
            ai_features=ai_subset,
            human_features=human_subset,
            n_splits=n_splits
        )

        results[name] = {
            "num_features": len(indices),
            "accuracy": f"{metrics['accuracy_mean']:.3f} ± {metrics['accuracy_std']:.3f}",
            "auc": f"{metrics['auc_mean']:.3f} ± {metrics['auc_std']:.3f}",
            "f1": f"{metrics['f1_mean']:.3f} ± {metrics['f1_std']:.3f}",
            "accuracy_mean": metrics["accuracy_mean"],
            "auc_mean": metrics["auc_mean"],
        }

        logger.info(f"  AUC: {metrics['auc_mean']:.3f} ± {metrics['auc_std']:.3f}")

    # Save comparison
    output_path = Path(output_dir) / dataset_name / "classification"
    output_path.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path / "feature_comparison.json")

    # Create comparison table
    df = pd.DataFrame(results).T
    df.to_csv(output_path / "feature_comparison.csv")

    return results


def evaluate_by_depth(
        d_file_dir: str,
        classifier: PSSClassifier,
        window_size: int = 50,
        stride: int = 10,
        gamma: float = 0.25,
        output_dir: str = "results",
        dataset_name: str = "pg19"
) -> dict:
    """
    Evaluate classifier performance at each paraphrase depth.

    Args:
        d_file_dir: Directory with D-files
        classifier: Trained classifier
        window_size: Window size for feature extraction
        stride: Stride for feature extraction
        gamma: Greenlist proportion
        output_dir: Output directory
        dataset_name: Dataset name

    Returns:
        Per-depth results
    """
    logger.info("Evaluating by paraphrase depth...")

    d_file_dir = Path(d_file_dir)
    calculator = PSSCalculator(window_size=window_size, stride=stride, gamma=gamma)

    results = {}

    for depth in range(9):  # D0 to D8
        ai_path = d_file_dir / f"AI_D{depth}.npy"
        hu_path = d_file_dir / f"HU_D{depth}.npy"

        if not ai_path.exists():
            continue

        # Load D-files for this depth
        ai_seqs = np.load(ai_path, allow_pickle=True)
        hu_seqs = np.load(hu_path, allow_pickle=True)

        # Create single-depth d_files dict
        ai_d_files = {depth: [list(s) for s in ai_seqs]}
        hu_d_files = {depth: [list(s) for s in hu_seqs]}

        # Extract features
        ai_features = calculator.compute_pss_batch(ai_d_files)
        hu_features = calculator.compute_pss_batch(hu_d_files)

        # Predict
        X = np.vstack([ai_features, hu_features])
        y = np.array([1] * len(ai_features) + [0] * len(hu_features))

        y_pred = classifier.predict(X)
        y_proba = classifier.predict_proba(X)[:, 1]

        # Compute metrics
        metrics = compute_metrics(y, y_pred, y_proba)

        results[f"D{depth}"] = {
            "accuracy": metrics["accuracy"],
            "auc": metrics["auc"],
            "f1": metrics["f1"],
            "tpr": metrics["tpr"],
            "fpr": metrics["fpr"],
        }

        logger.info(f"D{depth}: Acc={metrics['accuracy']:.3f}, AUC={metrics['auc']:.3f}")

    # Save results
    output_path = Path(output_dir) / dataset_name / "classification"
    output_path.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path / "per_depth_results.json")

    # Create summary table
    df = pd.DataFrame(results).T
    df.to_csv(output_path / "per_depth_results.csv")

    return results


def evaluate_tpr_at_fpr(
        ai_features: np.ndarray,
        human_features: np.ndarray,
        classifier: PSSClassifier,
        fpr_thresholds: list = [0.01, 0.05, 0.10],
        output_dir: str = "results",
        dataset_name: str = "pg19"
) -> dict:
    """
    Evaluate TPR at fixed FPR thresholds.

    Args:
        ai_features: AI features
        human_features: Human features
        classifier: Trained classifier
        fpr_thresholds: FPR thresholds
        output_dir: Output directory
        dataset_name: Dataset name

    Returns:
        TPR@FPR results
    """
    logger.info("Computing TPR at fixed FPR thresholds...")

    X = np.vstack([ai_features, human_features])
    y = np.array([1] * len(ai_features) + [0] * len(human_features))

    results = classifier.compute_tpr_at_fpr(X, y, fpr_thresholds)

    for fpr in fpr_thresholds:
        tpr = results[f"tpr_at_fpr_{fpr}"]
        logger.info(f"TPR @ FPR={fpr}: {tpr:.3f}")

    # Save results
    output_path = Path(output_dir) / dataset_name / "classification"
    save_results(results, output_path / "tpr_at_fpr.json")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate classifiers"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="pg19",
        help="Dataset name"
    )
    parser.add_argument(
        "--feature-dir",
        type=str,
        help="Directory containing extracted features"
    )
    parser.add_argument(
        "--d-file-dir",
        type=str,
        help="Directory containing D-files (for per-depth evaluation)"
    )
    parser.add_argument(
        "--by-depth",
        action="store_true",
        help="Evaluate performance at each depth"
    )
    parser.add_argument(
        "--compare-features",
        action="store_true",
        help="Compare different feature sets"
    )
    parser.add_argument(
        "--tpr-fpr",
        action="store_true",
        help="Compute TPR at fixed FPR"
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=30,
        help="Number of train/test splits"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level"
    )

    args = parser.parse_args()

    # Setup
    setup_logging(level=args.log_level)
    set_seed(args.seed)

    logger.info("=" * 60)
    logger.info("PSS Watermark Detection - Classification")
    logger.info("=" * 60)

    # Determine paths
    feature_dir = args.feature_dir or f"results/{args.dataset}/pss"
    d_file_dir = args.d_file_dir or f"results/{args.dataset}/detection"

    # Load features
    if not Path(feature_dir).exists():
        logger.error(f"Feature directory not found: {feature_dir}")
        logger.error("Run PSS analysis first: python scripts/run_pss_analysis.py")
        sys.exit(1)

    ai_features, human_features = load_features(feature_dir)

    # Train classifier
    logger.info("Training classifier...")
    classifier, metrics = train_classifier(
        ai_features=ai_features,
        human_features=human_features,
        n_splits=args.n_splits
    )

    logger.info(f"Overall: AUC={metrics['auc_mean']:.3f} ± {metrics['auc_std']:.3f}")

    # Compare feature sets
    if args.compare_features:
        compare_feature_sets(
            ai_features=ai_features,
            human_features=human_features,
            output_dir=args.output_dir,
            dataset_name=args.dataset,
            n_splits=args.n_splits
        )

    # Evaluate by depth
    if args.by_depth and Path(d_file_dir).exists():
        evaluate_by_depth(
            d_file_dir=d_file_dir,
            classifier=classifier,
            output_dir=args.output_dir,
            dataset_name=args.dataset
        )

    # TPR at FPR
    if args.tpr_fpr:
        evaluate_tpr_at_fpr(
            ai_features=ai_features,
            human_features=human_features,
            classifier=classifier,
            output_dir=args.output_dir,
            dataset_name=args.dataset
        )

    logger.info("Classification complete!")


if __name__ == "__main__":
    main()
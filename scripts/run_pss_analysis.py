"""
PSS analysis script for PSS Watermark Detection.

Usage:
    python scripts/run_pss_analysis.py --config configs/experiment_config.yaml
    python scripts/run_pss_analysis.py --dataset pg19 --window 50 --stride 10
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pss import FeatureExtractor, PSSCalculator, PSSClassifier
from src.pss.classifier import train_classifier
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_d_files(d_file_dir: str, text_type: str = "ai") -> dict:
    """
    Load D-files from directory.

    Args:
        d_file_dir: Directory containing D-files
        text_type: Type of text ('ai' or 'human')

    Returns:
        Dictionary mapping depth -> list of binary sequences
    """
    d_file_dir = Path(d_file_dir)
    prefix = "AI" if text_type == "ai" else "HU"

    d_files = {}
    for depth in range(9):  # D0 through D8
        filepath = d_file_dir / f"{prefix}_D{depth}.npy"
        if filepath.exists():
            data = np.load(filepath, allow_pickle=True)
            d_files[depth] = [list(seq) for seq in data]
            logger.info(f"Loaded {prefix}_D{depth}: {len(d_files[depth])} sequences")

    return d_files


def extract_pss_features(
    ai_d_files: dict,
    human_d_files: dict,
    window_size: int = 50,
    stride: int = 10,
    gamma: float = 0.25
) -> tuple:
    """
    Extract PSS + static features from D-files.

    Args:
        ai_d_files: AI binary sequences by depth
        human_d_files: Human binary sequences by depth
        window_size: Rolling window size
        stride: Window stride
        gamma: Greenlist proportion

    Returns:
        Tuple of (ai_features, human_features, feature_names)
    """
    logger.info("Extracting PSS features...")
    logger.info(f"  Window: {window_size}, Stride: {stride}")

    # Initialize calculator
    calculator = PSSCalculator(
        window_size=window_size,
        stride=stride,
        gamma=gamma
    )

    # Extract AI features
    with timer("AI feature extraction"):
        ai_features = calculator.compute_pss_batch(ai_d_files)
    logger.info(f"AI features shape: {ai_features.shape}")

    # Extract Human features
    with timer("Human feature extraction"):
        human_features = calculator.compute_pss_batch(human_d_files)
    logger.info(f"Human features shape: {human_features.shape}")

    feature_names = calculator.get_feature_names()

    return ai_features, human_features, feature_names


def analyze_features(
    ai_features: np.ndarray,
    human_features: np.ndarray,
    feature_names: list,
    output_dir: str,
    dataset_name: str = "pg19"
) -> dict:
    """
    Analyze extracted features.

    Args:
        ai_features: AI feature matrix
        human_features: Human feature matrix
        feature_names: List of feature names
        output_dir: Output directory
        dataset_name: Dataset name

    Returns:
        Feature analysis results
    """
    logger.info("Analyzing features...")

    output_path = Path(output_dir) / dataset_name / "pss"
    output_path.mkdir(parents=True, exist_ok=True)

    # Feature statistics
    analysis = {
        "ai": {
            "mean": ai_features.mean(axis=0).tolist(),
            "std": ai_features.std(axis=0).tolist(),
            "min": ai_features.min(axis=0).tolist(),
            "max": ai_features.max(axis=0).tolist(),
        },
        "human": {
            "mean": human_features.mean(axis=0).tolist(),
            "std": human_features.std(axis=0).tolist(),
            "min": human_features.min(axis=0).tolist(),
            "max": human_features.max(axis=0).tolist(),
        },
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "num_ai_samples": len(ai_features),
        "num_human_samples": len(human_features),
    }

    # Feature discriminability (difference in means / pooled std)
    discriminability = []
    for i in range(len(feature_names)):
        ai_mean = ai_features[:, i].mean()
        human_mean = human_features[:, i].mean()
        pooled_std = np.sqrt(
            (ai_features[:, i].var() + human_features[:, i].var()) / 2
        )
        d = abs(ai_mean - human_mean) / pooled_std if pooled_std > 0 else 0
        discriminability.append(d)

    analysis["discriminability"] = dict(zip(feature_names, discriminability))

    # Save analysis
    save_results(analysis, output_path / "feature_analysis.json")

    # Save features as numpy arrays
    np.save(output_path / "ai_features.npy", ai_features)
    np.save(output_path / "human_features.npy", human_features)

    # Log top discriminative features
    sorted_features = sorted(
        analysis["discriminability"].items(),
        key=lambda x: x[1],
        reverse=True
    )
    logger.info("Top 5 discriminative features:")
    for name, score in sorted_features[:5]:
        logger.info(f"  {name}: {score:.3f}")

    return analysis


def run_classification(
    ai_features: np.ndarray,
    human_features: np.ndarray,
    feature_names: list,
    output_dir: str,
    dataset_name: str = "pg19",
    n_splits: int = 30,
    test_size: float = 0.3
) -> dict:
    """
    Train and evaluate classifier.

    Args:
        ai_features: AI feature matrix
        human_features: Human feature matrix
        feature_names: Feature names
        output_dir: Output directory
        dataset_name: Dataset name
        n_splits: Number of random splits
        test_size: Test set proportion

    Returns:
        Classification results
    """
    logger.info(f"Training classifier with {n_splits} splits...")

    output_path = Path(output_dir) / dataset_name / "classification"
    output_path.mkdir(parents=True, exist_ok=True)

    # Train classifier
    with timer("Classifier training"):
        classifier, metrics = train_classifier(
            ai_features=ai_features,
            human_features=human_features,
            test_size=test_size,
            n_splits=n_splits
        )

    # Log results
    logger.info("Classification Results:")
    logger.info(f"  Accuracy: {metrics['accuracy_mean']:.3f} ± {metrics['accuracy_std']:.3f}")
    logger.info(f"  AUC:      {metrics['auc_mean']:.3f} ± {metrics['auc_std']:.3f}")
    logger.info(f"  F1:       {metrics['f1_mean']:.3f} ± {metrics['f1_std']:.3f}")

    # Get feature importance
    importance = classifier.get_feature_importance()
    metrics["feature_importance"] = importance

    # Save results
    save_results(metrics, output_path / "classification_results.json")
    classifier.save(output_path / "classifier.pkl")

    # Save top features
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    logger.info("Top 5 important features:")
    for name, imp in sorted_importance[:5]:
        logger.info(f"  {name}: {imp:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Extract PSS features and analyze classification performance"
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
        "--input-dir",
        type=str,
        help="Directory containing D-files"
    )
    parser.add_argument(
        "--window",
        type=int,
        default=50,
        help="Rolling window size"
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Window stride"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.25,
        help="Greenlist proportion"
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=30,
        help="Number of train/test splits"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Test set proportion"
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
    logger.info("PSS Watermark Detection - PSS Analysis")
    logger.info("=" * 60)

    # Load config if available
    try:
        config = load_config(args.config)
        pss_config = config.get("pss", {})
        class_config = config.get("classification", {})

        window_size = args.window or pss_config.get("window_size", 50)
        stride = args.stride or pss_config.get("stride", 10)
        n_splits = args.n_splits or class_config.get("n_splits", 30)
    except FileNotFoundError:
        logger.warning(f"Config not found: {args.config}, using CLI args")
        window_size = args.window
        stride = args.stride
        n_splits = args.n_splits

    # Determine input directory
    if args.input_dir:
        input_dir = args.input_dir
    else:
        input_dir = f"results/{args.dataset}/detection"

    # Check input exists
    if not Path(input_dir).exists():
        logger.error(f"Input directory not found: {input_dir}")
        logger.error("Run detection first: python scripts/run_detection.py")
        sys.exit(1)

    # Load D-files
    ai_d_files = load_d_files(input_dir, "ai")
    human_d_files = load_d_files(input_dir, "human")

    if not ai_d_files or not human_d_files:
        logger.error("No D-files found")
        sys.exit(1)

    # Extract features
    ai_features, human_features, feature_names = extract_pss_features(
        ai_d_files=ai_d_files,
        human_d_files=human_d_files,
        window_size=window_size,
        stride=stride,
        gamma=args.gamma
    )

    # Analyze features
    analyze_features(
        ai_features=ai_features,
        human_features=human_features,
        feature_names=feature_names,
        output_dir=args.output_dir,
        dataset_name=args.dataset
    )

    # Run classification
    run_classification(
        ai_features=ai_features,
        human_features=human_features,
        feature_names=feature_names,
        output_dir=args.output_dir,
        dataset_name=args.dataset,
        n_splits=n_splits,
        test_size=args.test_size
    )

    logger.info("PSS analysis complete!")


if __name__ == "__main__":
    main()
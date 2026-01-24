"""
Cross-domain evaluation script for PSS Watermark Detection.

Usage:
    python scripts/run_cross_domain.py --all-pairs
    python scripts/run_cross_domain.py --train pg19 --test cnn_dailymail
    python scripts/run_cross_domain.py --universal  # Universal classifier
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pss import PSSClassifier
from src.evaluation import (
    CrossDomainEvaluator,
    evaluate_cross_domain,
    create_cross_domain_summary_table,
    save_results as eval_save_results
)
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_dataset_features(dataset_name: str, feature_dir: str = "results") -> tuple:
    """Load features for a dataset."""
    feature_path = Path(feature_dir) / dataset_name / "pss"

    ai_features = np.load(feature_path / "ai_features.npy")
    human_features = np.load(feature_path / "human_features.npy")

    logger.info(f"Loaded {dataset_name}: AI={ai_features.shape}, Human={human_features.shape}")

    return ai_features, human_features


def evaluate_single_pair(
        train_dataset: str,
        test_dataset: str,
        feature_dir: str = "results",
        output_dir: str = "results"
) -> dict:
    """
    Evaluate single train-test dataset pair.

    Args:
        train_dataset: Training dataset name
        test_dataset: Test dataset name
        feature_dir: Directory with extracted features
        output_dir: Output directory

    Returns:
        Evaluation metrics
    """
    logger.info(f"Evaluating: Train={train_dataset} -> Test={test_dataset}")

    # Load features
    train_ai, train_human = load_dataset_features(train_dataset, feature_dir)
    test_ai, test_human = load_dataset_features(test_dataset, feature_dir)

    # Create classifier
    classifier = PSSClassifier()

    # Evaluate
    results = evaluate_cross_domain(
        classifier=classifier,
        train_ai_features=train_ai,
        train_human_features=train_human,
        test_ai_features=test_ai,
        test_human_features=test_human,
        train_name=train_dataset,
        test_name=test_dataset
    )

    # Log results
    test_metrics = results["test_metrics"]
    logger.info(f"  Test Accuracy: {test_metrics['accuracy']:.3f}")
    logger.info(f"  Test AUC: {test_metrics['auc']:.3f}")
    logger.info(f"  Generalization Gap (AUC): {results['generalization_gap']['auc']:.3f}")

    return results


def evaluate_all_pairs(
        datasets: list,
        feature_dir: str = "results",
        output_dir: str = "results"
) -> pd.DataFrame:
    """
    Evaluate all dataset pairs.

    Args:
        datasets: List of dataset names
        feature_dir: Directory with extracted features
        output_dir: Output directory

    Returns:
        DataFrame with all results
    """
    logger.info(f"Evaluating all pairs for datasets: {datasets}")

    # Load all features
    features_by_domain = {}
    for dataset in datasets:
        try:
            ai, human = load_dataset_features(dataset, feature_dir)
            X = np.vstack([ai, human])
            y = np.array([1] * len(ai) + [0] * len(human))
            features_by_domain[dataset] = (X, y)
        except FileNotFoundError:
            logger.warning(f"Features not found for {dataset}, skipping")

    if len(features_by_domain) < 2:
        logger.error("Need at least 2 datasets for cross-domain evaluation")
        return pd.DataFrame()

    # Evaluate all pairs
    evaluator = CrossDomainEvaluator()
    results_df = evaluator.evaluate_all_pairs(
        classifier_class=PSSClassifier,
        features_by_domain=features_by_domain
    )

    # Save results
    output_path = Path(output_dir) / "cross_domain"
    output_path.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(output_path / "all_pairs.csv", index=False)

    # Create pivot table
    pivot = create_cross_domain_summary_table(results_df, "test_auc")
    pivot.to_csv(output_path / "auc_matrix.csv")

    logger.info("\nCross-Domain AUC Matrix:")
    logger.info(pivot.to_string())

    # Compute summary statistics
    same_domain = results_df[results_df["is_same_domain"]]
    diff_domain = results_df[~results_df["is_same_domain"]]

    summary = {
        "same_domain_avg_auc": same_domain["test_auc"].mean(),
        "cross_domain_avg_auc": diff_domain["test_auc"].mean(),
        "avg_generalization_gap": diff_domain["generalization_gap_auc"].mean(),
    }

    logger.info(f"\nSame-domain avg AUC: {summary['same_domain_avg_auc']:.3f}")
    logger.info(f"Cross-domain avg AUC: {summary['cross_domain_avg_auc']:.3f}")
    logger.info(f"Avg generalization gap: {summary['avg_generalization_gap']:.3f}")

    save_results(summary, output_path / "summary.json")

    return results_df


def evaluate_universal_classifier(
        train_config: dict,
        test_configs: list,
        feature_dir: str = "results",
        output_dir: str = "results"
) -> dict:
    """
    Evaluate universal classifier.

    The universal classifier is trained on a single configuration
    and tested on multiple configurations.

    Args:
        train_config: Training configuration
        test_configs: List of test configurations
        feature_dir: Directory with features
        output_dir: Output directory

    Returns:
        Evaluation results
    """
    logger.info("Evaluating universal classifier...")
    logger.info(f"Train config: {train_config}")

    # Load training features
    train_dataset = train_config.get("dataset", "pg19")
    train_ai, train_human = load_dataset_features(train_dataset, feature_dir)

    # Prepare training data
    X_train = np.vstack([train_ai, train_human])
    y_train = np.array([1] * len(train_ai) + [0] * len(train_human))

    # Train classifier
    classifier = PSSClassifier()
    classifier.fit(X_train, y_train)

    results = {
        "train_config": train_config,
        "test_results": {}
    }

    # Evaluate on each test config
    for test_config in test_configs:
        config_name = test_config.get("name", test_config.get("dataset"))
        test_dataset = test_config.get("dataset", "pg19")

        logger.info(f"Testing: {config_name}")

        try:
            test_ai, test_human = load_dataset_features(test_dataset, feature_dir)

            X_test = np.vstack([test_ai, test_human])
            y_test = np.array([1] * len(test_ai) + [0] * len(test_human))

            # Evaluate
            metrics = classifier.evaluate(X_test, y_test)
            tpr_fpr = classifier.compute_tpr_at_fpr(X_test, y_test)
            metrics.update(tpr_fpr)

            results["test_results"][config_name] = {
                "config": test_config,
                "metrics": metrics
            }

            logger.info(f"  Accuracy: {metrics['accuracy']:.3f}, AUC: {metrics['auc']:.3f}")

        except FileNotFoundError:
            logger.warning(f"Features not found for {test_dataset}")
            results["test_results"][config_name] = {"error": "features not found"}

    # Save results
    output_path = Path(output_dir) / "universal_classifier"
    output_path.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path / "results.json")

    # Save classifier
    classifier.save(output_path / "classifier.pkl")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate cross-domain generalization"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--train",
        type=str,
        help="Training dataset"
    )
    parser.add_argument(
        "--test",
        type=str,
        help="Test dataset"
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="Evaluate all dataset pairs"
    )
    parser.add_argument(
        "--universal",
        action="store_true",
        help="Evaluate universal classifier"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["pg19", "cnn_dailymail", "wikitext"],
        help="Datasets to evaluate"
    )
    parser.add_argument(
        "--feature-dir",
        type=str,
        default="results",
        help="Directory with extracted features"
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
    logger.info("PSS Watermark Detection - Cross-Domain Evaluation")
    logger.info("=" * 60)

    # Load config for universal classifier settings
    try:
        config = load_config(args.config)
        universal_config = config.get("universal_classifier", {})
    except FileNotFoundError:
        universal_config = {}

    # Evaluate all pairs
    if args.all_pairs:
        evaluate_all_pairs(
            datasets=args.datasets,
            feature_dir=args.feature_dir,
            output_dir=args.output_dir
        )

    # Evaluate single pair
    elif args.train and args.test:
        evaluate_single_pair(
            train_dataset=args.train,
            test_dataset=args.test,
            feature_dir=args.feature_dir,
            output_dir=args.output_dir
        )

    # Universal classifier
    elif args.universal:
        train_config = universal_config.get("train_config", {
            "dataset": "pg19",
            "llm": "llama-3-8b",
            "paraphraser": "mistral-7b"
        })

        test_configs = universal_config.get("test_configs", [
            {"name": "baseline", "dataset": "pg19"},
            {"name": "change_domain_cnn", "dataset": "cnn_dailymail"},
            {"name": "change_domain_wiki", "dataset": "wikitext"},
        ])

        evaluate_universal_classifier(
            train_config=train_config,
            test_configs=test_configs,
            feature_dir=args.feature_dir,
            output_dir=args.output_dir
        )

    else:
        logger.info("No evaluation mode specified. Use --all-pairs, --universal, or --train/--test")
        logger.info("Run with --help for more information")

    logger.info("Cross-domain evaluation complete!")


if __name__ == "__main__":
    main()
"""
Baseline evaluation script for PSS Watermark Detection.

Usage:
    python scripts/run_baselines.py --dataset pg19
    python scripts/run_baselines.py --method binoculars
    python scripts/run_baselines.py --all  # All baselines
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines import (
    get_baseline,
    evaluate_baselines,
    DeepTextMarkDetector,
    BinocularsDetector,
    RADARDetector
)
from src.evaluation import compute_metrics, compute_tpr_at_fpr
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_texts(
        dataset_name: str,
        data_dir: str = "data",
        depth: int = 0
) -> tuple:
    """
    Load AI and human texts for evaluation.

    Args:
        dataset_name: Dataset name
        data_dir: Data directory
        depth: Paraphrase depth for AI texts (0 = original watermarked)

    Returns:
        Tuple of (ai_texts, human_texts, labels)
    """
    data_path = Path(data_dir) / dataset_name

    # Load human texts
    human_path = data_path / "human_texts.csv"
    human_df = pd.read_csv(human_path)
    human_texts = human_df["text"].tolist()

    # Load AI texts at specified depth
    # Look in paraphrased directory
    para_dirs = list((data_path / "paraphrased").glob("*"))
    if para_dirs:
        ai_path = para_dirs[0] / f"P{depth}.csv"
        if ai_path.exists():
            ai_df = pd.read_csv(ai_path)
            ai_texts = ai_df["text"].tolist()
        else:
            # Try watermarked directory
            wm_files = list((data_path / "watermarked").glob("*.csv"))
            if wm_files:
                ai_df = pd.read_csv(wm_files[0])
                ai_texts = ai_df["text"].tolist()
            else:
                raise FileNotFoundError(f"No AI texts found for {dataset_name}")
    else:
        raise FileNotFoundError(f"No paraphrased texts found for {dataset_name}")

    logger.info(f"Loaded {len(ai_texts)} AI texts and {len(human_texts)} human texts")

    # Create labels (1 = AI, 0 = human)
    texts = ai_texts + human_texts
    labels = [1] * len(ai_texts) + [0] * len(human_texts)

    return texts, labels


def evaluate_single_baseline(
        baseline_name: str,
        texts: list,
        labels: list,
        output_dir: str,
        dataset_name: str = "pg19",
        **kwargs
) -> dict:
    """
    Evaluate a single baseline method.

    Args:
        baseline_name: Name of baseline (deeptextmark, binoculars, radar)
        texts: List of texts
        labels: True labels
        output_dir: Output directory
        dataset_name: Dataset name
        **kwargs: Additional arguments for detector

    Returns:
        Evaluation metrics
    """
    logger.info(f"Evaluating baseline: {baseline_name}")

    # Initialize detector
    detector = get_baseline(baseline_name, **kwargs)

    # Run detection
    with timer(f"{baseline_name} detection"):
        predictions = detector.detect_batch(texts, show_progress=True)

    # Extract predictions and scores
    y_pred = [int(p["is_ai_generated"]) for p in predictions]
    y_score = [p.get("score", float(p["is_ai_generated"])) for p in predictions]

    # Compute metrics
    metrics = compute_metrics(labels, y_pred, y_score)
    tpr_fpr = compute_tpr_at_fpr(labels, y_score)
    metrics.update(tpr_fpr)

    # Log results
    logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
    logger.info(f"  AUC: {metrics['auc']:.3f}")
    logger.info(f"  TPR @ FPR=0.01: {metrics.get('tpr_at_fpr_0.01', 0):.3f}")

    # Save results
    output_path = Path(output_dir) / "baselines" / dataset_name
    output_path.mkdir(parents=True, exist_ok=True)
    save_results(metrics, output_path / f"{baseline_name}_results.json")

    return metrics


def evaluate_all_baselines(
        texts: list,
        labels: list,
        output_dir: str,
        dataset_name: str = "pg19",
        baselines: list = ["deeptextmark", "binoculars", "radar"]
) -> dict:
    """
    Evaluate all baseline methods.

    Args:
        texts: List of texts
        labels: True labels
        output_dir: Output directory
        dataset_name: Dataset name
        baselines: List of baseline names

    Returns:
        Dictionary with results for each baseline
    """
    logger.info(f"Evaluating baselines: {baselines}")

    all_results = {}

    for baseline_name in baselines:
        try:
            metrics = evaluate_single_baseline(
                baseline_name=baseline_name,
                texts=texts,
                labels=labels,
                output_dir=output_dir,
                dataset_name=dataset_name
            )
            all_results[baseline_name] = metrics
        except Exception as e:
            logger.error(f"Error evaluating {baseline_name}: {e}")
            all_results[baseline_name] = {"error": str(e)}

    # Create comparison table
    comparison = []
    for name, metrics in all_results.items():
        if "error" not in metrics:
            comparison.append({
                "method": name,
                "accuracy": metrics.get("accuracy", 0),
                "auc": metrics.get("auc", 0),
                "f1": metrics.get("f1", 0),
                "tpr_at_fpr_0.01": metrics.get("tpr_at_fpr_0.01", 0),
                "tpr_at_fpr_0.05": metrics.get("tpr_at_fpr_0.05", 0),
            })

    df = pd.DataFrame(comparison)

    # Save comparison
    output_path = Path(output_dir) / "baselines" / dataset_name
    output_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path / "comparison.csv", index=False)
    save_results(all_results, output_path / "all_results.json")

    # Print comparison table
    logger.info("\nBaseline Comparison:")
    logger.info(df.to_string(index=False))

    return all_results


def compare_with_pss(
        pss_results_path: str,
        baseline_results: dict,
        output_dir: str,
        dataset_name: str = "pg19"
) -> pd.DataFrame:
    """
    Compare baselines with PSS results.

    Args:
        pss_results_path: Path to PSS classification results
        baseline_results: Dictionary of baseline results
        output_dir: Output directory
        dataset_name: Dataset name

    Returns:
        Comparison DataFrame
    """
    logger.info("Comparing baselines with PSS...")

    # Load PSS results
    import json
    with open(pss_results_path) as f:
        pss_results = json.load(f)

    # Build comparison
    comparison = [{
        "method": "PSS (Ours)",
        "accuracy": pss_results.get("accuracy_mean", 0),
        "auc": pss_results.get("auc_mean", 0),
        "f1": pss_results.get("f1_mean", 0),
    }]

    for name, metrics in baseline_results.items():
        if "error" not in metrics:
            comparison.append({
                "method": name,
                "accuracy": metrics.get("accuracy", 0),
                "auc": metrics.get("auc", 0),
                "f1": metrics.get("f1", 0),
            })

    df = pd.DataFrame(comparison)

    # Save
    output_path = Path(output_dir) / "baselines" / dataset_name
    df.to_csv(output_path / "pss_vs_baselines.csv", index=False)

    logger.info("\nPSS vs Baselines:")
    logger.info(df.to_string(index=False))

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate baseline methods"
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
        "--method",
        type=str,
        choices=["deeptextmark", "binoculars", "radar"],
        help="Specific baseline to evaluate"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all baselines"
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=0,
        help="Paraphrase depth for AI texts"
    )
    parser.add_argument(
        "--compare-pss",
        action="store_true",
        help="Compare with PSS results"
    )
    parser.add_argument(
        "--pss-results",
        type=str,
        help="Path to PSS results JSON"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Data directory"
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
    logger.info("PSS Watermark Detection - Baseline Evaluation")
    logger.info("=" * 60)

    # Load texts
    try:
        texts, labels = load_texts(
            dataset_name=args.dataset,
            data_dir=args.data_dir,
            depth=args.depth
        )
    except FileNotFoundError as e:
        logger.error(f"Error loading texts: {e}")
        logger.error("Make sure you have run the data pipeline first")
        sys.exit(1)

    # Evaluate
    if args.all or (not args.method):
        baseline_results = evaluate_all_baselines(
            texts=texts,
            labels=labels,
            output_dir=args.output_dir,
            dataset_name=args.dataset
        )
    else:
        baseline_results = {
            args.method: evaluate_single_baseline(
                baseline_name=args.method,
                texts=texts,
                labels=labels,
                output_dir=args.output_dir,
                dataset_name=args.dataset
            )
        }

    # Compare with PSS
    if args.compare_pss:
        pss_path = args.pss_results or f"results/{args.dataset}/classification/classification_results.json"
        if Path(pss_path).exists():
            compare_with_pss(
                pss_results_path=pss_path,
                baseline_results=baseline_results,
                output_dir=args.output_dir,
                dataset_name=args.dataset
            )
        else:
            logger.warning(f"PSS results not found: {pss_path}")

    logger.info("Baseline evaluation complete!")


if __name__ == "__main__":
    main()
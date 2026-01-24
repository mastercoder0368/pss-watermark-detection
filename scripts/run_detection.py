"""
Watermark detection script for PSS Watermark Detection.

Usage:
    python scripts/run_detection.py --config configs/experiment_config.yaml
    python scripts/run_detection.py --dataset pg19 --llm llama-3-8b
    python scripts/run_detection.py --input-dir data/pg19/paraphrased
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detection import WatermarkDetector
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_texts_by_depth(input_dir: str, max_depth: int = 8) -> dict:
    """
    Load paraphrased texts at each depth.

    Args:
        input_dir: Directory containing P0.csv, P1.csv, ..., P8.csv
        max_depth: Maximum depth to load

    Returns:
        Dictionary mapping depth -> list of texts
    """
    input_dir = Path(input_dir)
    texts_by_depth = {}

    for depth in range(max_depth + 1):
        filepath = input_dir / f"P{depth}.csv"
        if filepath.exists():
            df = pd.read_csv(filepath)
            texts_by_depth[depth] = df["text"].tolist()
            logger.info(f"Loaded D{depth}: {len(texts_by_depth[depth])} texts")
        else:
            logger.warning(f"File not found: {filepath}")

    return texts_by_depth


def extract_d_files(
    texts_by_depth: dict,
    human_texts: list,
    detector: WatermarkDetector,
    output_dir: str,
    dataset_name: str = "pg19"
) -> tuple:
    """
    Extract D-files (binary sequences) for AI and human texts.

    Args:
        texts_by_depth: Dict mapping depth -> AI texts
        human_texts: List of human texts
        detector: WatermarkDetector instance
        output_dir: Output directory
        dataset_name: Dataset name

    Returns:
        Tuple of (ai_d_files, human_d_files)
    """
    output_path = Path(output_dir) / dataset_name / "detection"
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract AI D-files
    logger.info("Extracting AI text binary sequences...")
    with timer("AI D-file extraction"):
        ai_d_files = detector.extract_d_files(
            texts_by_depth=texts_by_depth,
            output_dir=str(output_path),
            text_type="ai",
            show_progress=True
        )

    # Extract Human D-files (same text at all depths)
    logger.info("Extracting Human text binary sequences...")
    human_by_depth = {depth: human_texts for depth in texts_by_depth.keys()}

    with timer("Human D-file extraction"):
        human_d_files = detector.extract_d_files(
            texts_by_depth=human_by_depth,
            output_dir=str(output_path),
            text_type="human",
            show_progress=True
        )

    # Save detection statistics
    stats = {
        "dataset": dataset_name,
        "num_ai_samples": len(next(iter(texts_by_depth.values()))),
        "num_human_samples": len(human_texts),
        "depths": list(texts_by_depth.keys()),
        "ai_avg_sequence_length": np.mean([
            len(seq) for seqs in ai_d_files.values() for seq in seqs
        ]),
        "human_avg_sequence_length": np.mean([
            len(seq) for seqs in human_d_files.values() for seq in seqs
        ])
    }
    save_results(stats, output_path / "detection_stats.json")

    logger.info(f"D-files saved to {output_path}")

    return ai_d_files, human_d_files


def compute_detection_metrics(
    ai_d_files: dict,
    human_d_files: dict,
    detector: WatermarkDetector,
    output_dir: str,
    dataset_name: str = "pg19"
) -> dict:
    """
    Compute z-score based detection metrics at each depth.

    Args:
        ai_d_files: AI binary sequences by depth
        human_d_files: Human binary sequences by depth
        detector: WatermarkDetector instance
        output_dir: Output directory
        dataset_name: Dataset name

    Returns:
        Dictionary with metrics by depth
    """
    logger.info("Computing z-score detection metrics...")

    results = {}

    for depth in ai_d_files.keys():
        ai_seqs = ai_d_files[depth]
        human_seqs = human_d_files.get(depth, human_d_files[0])

        # Compute z-scores
        ai_z_scores = [detector.compute_z_score(seq) for seq in ai_seqs]
        human_z_scores = [detector.compute_z_score(seq) for seq in human_seqs]

        # Detection decisions (z > threshold)
        ai_detected = sum(1 for z in ai_z_scores if z > detector.z_threshold)
        human_detected = sum(1 for z in human_z_scores if z > detector.z_threshold)

        # Metrics
        tpr = ai_detected / len(ai_z_scores) if ai_z_scores else 0
        fpr = human_detected / len(human_z_scores) if human_z_scores else 0

        results[f"D{depth}"] = {
            "ai_avg_z": np.mean(ai_z_scores),
            "ai_std_z": np.std(ai_z_scores),
            "human_avg_z": np.mean(human_z_scores),
            "human_std_z": np.std(human_z_scores),
            "tpr": tpr,
            "fpr": fpr,
            "threshold": detector.z_threshold
        }

        logger.info(
            f"D{depth}: AI z={np.mean(ai_z_scores):.2f}, "
            f"Human z={np.mean(human_z_scores):.2f}, "
            f"TPR={tpr:.3f}, FPR={fpr:.3f}"
        )

    # Save results
    output_path = Path(output_dir) / dataset_name / "detection"
    save_results(results, output_path / "zscore_metrics.json")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract binary sequences for watermark detection"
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
        "--llm",
        type=str,
        default="llama-3-8b",
        help="LLM used for watermarking"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.25,
        help="Gamma value for detection"
    )
    parser.add_argument(
        "--z-threshold",
        type=float,
        default=4.0,
        help="Z-score threshold for detection"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        help="Directory with paraphrased texts"
    )
    parser.add_argument(
        "--human-file",
        type=str,
        help="Path to human texts CSV"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory"
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=8,
        help="Maximum paraphrase depth"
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
    logger.info("PSS Watermark Detection - D-File Extraction")
    logger.info("=" * 60)

    # Load config if available
    try:
        config = load_config(args.config)
        det_config = config.get("detection", {})

        gamma = args.gamma or det_config.get("gamma", 0.25)
        z_threshold = args.z_threshold or det_config.get("z_threshold", 4.0)
    except FileNotFoundError:
        logger.warning(f"Config not found: {args.config}, using CLI args")
        gamma = args.gamma
        z_threshold = args.z_threshold

    # Initialize detector
    detector = WatermarkDetector(
        gamma=gamma,
        z_threshold=z_threshold
    )

    # Determine input paths
    if args.input_dir:
        input_dir = args.input_dir
    else:
        input_dir = f"data/{args.dataset}/paraphrased/{args.llm}"

    if args.human_file:
        human_file = args.human_file
    else:
        human_file = f"data/{args.dataset}/human_texts.csv"

    # Check inputs
    if not Path(input_dir).exists():
        logger.error(f"Input directory not found: {input_dir}")
        logger.error("Run paraphrasing first: python scripts/run_paraphrasing.py")
        sys.exit(1)

    if not Path(human_file).exists():
        logger.error(f"Human texts not found: {human_file}")
        sys.exit(1)

    # Load texts
    texts_by_depth = load_texts_by_depth(input_dir, args.max_depth)
    human_texts = pd.read_csv(human_file)["text"].tolist()

    # Extract D-files
    ai_d_files, human_d_files = extract_d_files(
        texts_by_depth=texts_by_depth,
        human_texts=human_texts,
        detector=detector,
        output_dir=args.output_dir,
        dataset_name=args.dataset
    )

    # Compute detection metrics
    compute_detection_metrics(
        ai_d_files=ai_d_files,
        human_d_files=human_d_files,
        detector=detector,
        output_dir=args.output_dir,
        dataset_name=args.dataset
    )

    logger.info("Detection complete!")


if __name__ == "__main__":
    main()
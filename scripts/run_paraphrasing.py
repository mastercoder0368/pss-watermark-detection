"""
Paraphrasing script for PSS Watermark Detection.

Usage:
    python scripts/run_paraphrasing.py --config configs/experiment_config.yaml
    python scripts/run_paraphrasing.py --paraphraser mistral-7b --iterations 8
    python scripts/run_paraphrasing.py --mixed  # Use alternating paraphrasers
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.paraphrasing import Paraphraser, MixedParaphraser, get_available_paraphrasers
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_watermarked_texts(input_path: str) -> list:
    """Load watermarked texts from CSV file."""
    df = pd.read_csv(input_path)
    texts = df["text"].tolist()
    logger.info(f"Loaded {len(texts)} watermarked texts from {input_path}")
    return texts


def paraphrase_iterative(
    texts: list,
    paraphraser_name: str = "mistral-7b",
    iterations: int = 8,
    output_dir: str = "data",
    dataset_name: str = "pg19",
    llm_name: str = "llama-3-8b",
    mixed: bool = False,
    mixed_models: list = None
) -> dict:
    """
    Perform iterative paraphrasing.

    Args:
        texts: Input texts (D0)
        paraphraser_name: Name of paraphraser
        iterations: Number of iterations (D1 to D{iterations})
        output_dir: Output directory
        dataset_name: Dataset name
        llm_name: LLM used for watermarking (for output path)
        mixed: Whether to use mixed paraphrasers
        mixed_models: List of models for mixed paraphrasing

    Returns:
        Dictionary mapping depth -> list of texts
    """
    logger.info(f"Starting iterative paraphrasing")
    logger.info(f"  Paraphraser: {paraphraser_name if not mixed else 'mixed'}")
    logger.info(f"  Iterations: {iterations}")
    logger.info(f"  Samples: {len(texts)}")

    # Set up output directory
    para_output_dir = Path(output_dir) / dataset_name / "paraphrased" / llm_name
    para_output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize paraphraser
    if mixed:
        if mixed_models is None:
            mixed_models = ["mistral-7b", "qwen2-7b"]
        paraphraser = MixedParaphraser(model_names=mixed_models)
        logger.info(f"  Mixed models: {mixed_models}")
    else:
        paraphraser = Paraphraser(model_name=paraphraser_name)

    # Save D0 (original watermarked)
    df_d0 = pd.DataFrame({"id": range(len(texts)), "text": texts, "depth": 0})
    df_d0.to_csv(para_output_dir / "P0.csv", index=False)

    # Perform iterative paraphrasing
    with timer(f"Paraphrasing {iterations} iterations"):
        results = paraphraser.paraphrase_iterative(
            texts=texts,
            iterations=iterations,
            save_intermediate=True,
            output_dir=str(para_output_dir),
            show_progress=True
        )

    # Save summary
    summary = {
        "dataset": dataset_name,
        "llm": llm_name,
        "paraphraser": paraphraser_name if not mixed else f"mixed:{mixed_models}",
        "iterations": iterations,
        "num_samples": len(texts),
        "depths_created": list(results.keys())
    }
    save_results(summary, para_output_dir / "summary.json")

    logger.info(f"Paraphrasing complete. Output: {para_output_dir}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Perform iterative paraphrasing for watermark robustness testing"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--paraphraser",
        type=str,
        choices=get_available_paraphrasers(),
        default="mistral-7b",
        help="Paraphraser model"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=8,
        help="Number of paraphrasing iterations (D1-D8)"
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
        help="Gamma value used in watermarking"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        help="Path to input watermarked texts CSV"
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Use mixed paraphrasers (alternating models)"
    )
    parser.add_argument(
        "--mixed-models",
        type=str,
        nargs="+",
        default=["mistral-7b", "qwen2-7b"],
        help="Models for mixed paraphrasing"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data",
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
    logger.info("PSS Watermark Detection - Iterative Paraphrasing")
    logger.info("=" * 60)

    # Load config if available
    try:
        config = load_config(args.config)
        para_config = config.get("paraphrasing", {})

        paraphraser_name = args.paraphraser or para_config.get("active_paraphraser", "mistral-7b")
        iterations = args.iterations or para_config.get("max_iterations", 8)
    except FileNotFoundError:
        logger.warning(f"Config not found: {args.config}, using CLI args")
        paraphraser_name = args.paraphraser
        iterations = args.iterations

    # Determine input file
    if args.input_file:
        input_path = args.input_file
    else:
        input_path = f"data/{args.dataset}/watermarked/{args.llm}_gamma{args.gamma}.csv"

    # Check if input exists
    if not Path(input_path).exists():
        logger.error(f"Input file not found: {input_path}")
        logger.error("Run watermarking first: python scripts/run_watermarking.py")
        sys.exit(1)

    # Load watermarked texts
    texts = load_watermarked_texts(input_path)

    # Perform paraphrasing
    paraphrase_iterative(
        texts=texts,
        paraphraser_name=paraphraser_name,
        iterations=iterations,
        output_dir=args.output_dir,
        dataset_name=args.dataset,
        llm_name=args.llm,
        mixed=args.mixed,
        mixed_models=args.mixed_models
    )

    logger.info("Paraphrasing complete!")


if __name__ == "__main__":
    main()
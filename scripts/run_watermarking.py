"""
Watermark generation script for PSS Watermark Detection.

Usage:
    python scripts/run_watermarking.py --config configs/experiment_config.yaml
    python scripts/run_watermarking.py --llm llama-3-8b --dataset pg19
    python scripts/run_watermarking.py --llm qwen2-7b --gamma 0.25 --delta 1.5
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.watermarking import WatermarkGenerator, get_available_llms
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def load_human_texts(dataset_path: str) -> list:
    """Load human texts from CSV file."""
    df = pd.read_csv(dataset_path)
    texts = df["text"].tolist()
    logger.info(f"Loaded {len(texts)} human texts from {dataset_path}")
    return texts


def generate_watermarked_texts(
    human_texts: list,
    llm_name: str = "llama-3-8b",
    gamma: float = 0.25,
    delta: float = 1.5,
    max_new_tokens: int = 1500,
    batch_size: int = 4,
    output_dir: str = "data",
    dataset_name: str = "pg19"
) -> list:
    """
    Generate watermarked texts from human text prompts.

    Args:
        human_texts: List of human texts (used as prompts)
        llm_name: Name of LLM to use
        gamma: Greenlist proportion
        delta: Logit bias
        max_new_tokens: Maximum tokens to generate
        batch_size: Batch size for generation
        output_dir: Output directory
        dataset_name: Dataset name for output path

    Returns:
        List of watermarked texts
    """
    logger.info(f"Generating watermarked text with {llm_name}")
    logger.info(f"  Parameters: gamma={gamma}, delta={delta}")
    logger.info(f"  Samples: {len(human_texts)}")

    # Initialize generator
    generator = WatermarkGenerator(
        llm_name=llm_name,
        gamma=gamma,
        delta=delta
    )

    # Create prompts from human texts (use first ~100 tokens as prompt)
    prompts = []
    for text in human_texts:
        # Use first sentence or first 200 characters as prompt
        prompt = text[:200].rsplit(" ", 1)[0] + "..."
        prompts.append(prompt)

    # Generate watermarked texts
    with timer(f"Generating {len(prompts)} watermarked texts"):
        watermarked_texts = generator.generate(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            show_progress=True
        )

    # Save watermarked texts
    output_path = Path(output_dir) / dataset_name / "watermarked" / f"{llm_name}_gamma{gamma}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        "id": range(len(watermarked_texts)),
        "prompt": prompts,
        "text": watermarked_texts,
        "llm": llm_name,
        "gamma": gamma,
        "delta": delta
    })
    df.to_csv(output_path, index=False)
    logger.info(f"Saved watermarked texts to {output_path}")

    # Compute and save watermark statistics
    stats = []
    for text in watermarked_texts[:10]:  # Sample for stats
        stat = generator.get_watermark_stats(text)
        stats.append({
            "z_score": stat["z_score"],
            "green_ratio": stat["green_ratio"],
            "token_count": stat["total_tokens"]
        })

    avg_z = sum(s["z_score"] for s in stats) / len(stats)
    avg_green = sum(s["green_ratio"] for s in stats) / len(stats)
    logger.info(f"Average z-score: {avg_z:.2f}, Average green ratio: {avg_green:.3f}")

    return watermarked_texts


def main():
    parser = argparse.ArgumentParser(
        description="Generate watermarked text for experiments"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--llm",
        type=str,
        choices=get_available_llms(),
        default="llama-3-8b",
        help="LLM for watermark generation"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="pg19",
        help="Dataset name"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        help="Path to input human texts CSV"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.25,
        help="Greenlist proportion"
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=1.5,
        help="Logit bias for green tokens"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1500,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size for generation"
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
    logger.info("PSS Watermark Detection - Watermark Generation")
    logger.info("=" * 60)

    # Load config if available
    try:
        config = load_config(args.config)
        wm_config = config.get("watermarking", {})

        # Use config values as defaults
        llm_name = args.llm or wm_config.get("active_llm", "llama-3-8b")
        gamma = args.gamma or wm_config.get("gamma", 0.25)
        delta = args.delta or wm_config.get("delta", 1.5)
        max_tokens = args.max_tokens or wm_config.get("max_new_tokens", 1500)
    except FileNotFoundError:
        logger.warning(f"Config not found: {args.config}, using CLI args")
        llm_name = args.llm
        gamma = args.gamma
        delta = args.delta
        max_tokens = args.max_tokens

    # Determine input file
    if args.input_file:
        input_path = args.input_file
    else:
        input_path = f"data/{args.dataset}/human_texts.csv"

    # Check if input exists
    if not Path(input_path).exists():
        logger.error(f"Input file not found: {input_path}")
        logger.error("Run dataset creation first: python scripts/run_dataset_creation.py")
        sys.exit(1)

    # Load human texts
    human_texts = load_human_texts(input_path)

    # Generate watermarked texts
    generate_watermarked_texts(
        human_texts=human_texts,
        llm_name=llm_name,
        gamma=gamma,
        delta=delta,
        max_new_tokens=max_tokens,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        dataset_name=args.dataset
    )

    logger.info("Watermark generation complete!")


if __name__ == "__main__":
    main()
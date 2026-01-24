"""
Dataset creation script for PSS Watermark Detection.

Usage:
    python scripts/run_dataset_creation.py --config configs/experiment_config.yaml
    python scripts/run_dataset_creation.py --dataset pg19 --num-samples 1000
    python scripts/run_dataset_creation.py --all
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import DatasetFactory, get_dataset
from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def create_dataset(
    dataset_name: str,
    num_samples: int = 1000,
    token_length: int = 1500,
    min_length: int = 300,
    output_dir: str = "data",
    seed: int = 42
) -> None:
    """
    Create a single dataset.
    
    Args:
        dataset_name: Name of dataset (pg19, cnn_dailymail, wikitext)
        num_samples: Number of samples to create
        token_length: Target token length per sample
        min_length: Minimum token length
        output_dir: Output directory
        seed: Random seed
    """
    logger.info(f"Creating dataset: {dataset_name}")
    logger.info(f"  Samples: {num_samples}, Token length: {token_length}")
    
    # Get loader
    loader = get_dataset(dataset_name)
    
    # Load and process
    with timer(f"Loading {dataset_name}"):
        texts = loader.load(
            num_samples=num_samples,
            token_length=token_length,
            min_length=min_length,
            seed=seed
        )
    
    # Get statistics
    stats = loader.get_statistics(texts)
    logger.info(f"Dataset statistics: {stats}")
    
    # Save dataset
    output_path = Path(output_dir) / dataset_name / "human_texts.csv"
    loader.load_and_save(
        output_path=output_path,
        num_samples=num_samples,
        token_length=token_length,
        min_length=min_length,
        seed=seed
    )
    
    # Save statistics
    stats_path = Path(output_dir) / dataset_name / "stats.json"
    save_results(stats, stats_path)
    
    logger.info(f"Saved {len(texts)} texts to {output_path}")


def create_all_datasets(config: dict) -> None:
    """
    Create all datasets specified in config.
    
    Args:
        config: Configuration dictionary
    """
    datasets_config = config.get("datasets", {})
    active_datasets = datasets_config.get("active", ["pg19"])
    
    seed = config.get("experiment", {}).get("seed", 42)
    output_dir = config.get("experiment", {}).get("output_dir", "data")
    
    for dataset_name in active_datasets:
        dataset_config = datasets_config.get(dataset_name, {})
        
        create_dataset(
            dataset_name=dataset_name,
            num_samples=dataset_config.get("num_samples", 1000),
            token_length=dataset_config.get("token_length", 1500),
            min_length=dataset_config.get("min_length", 300),
            output_dir=dataset_config.get("cache_dir", f"data/{dataset_name}"),
            seed=seed
        )


def main():
    parser = argparse.ArgumentParser(
        description="Create datasets for watermark detection experiments"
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
        choices=["pg19", "cnn_dailymail", "wikitext"],
        help="Specific dataset to create"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Create all datasets"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of samples per dataset"
    )
    parser.add_argument(
        "--token-length",
        type=int,
        default=1500,
        help="Token length per sample"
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
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(level=args.log_level)
    set_seed(args.seed)
    
    logger.info("=" * 60)
    logger.info("PSS Watermark Detection - Dataset Creation")
    logger.info("=" * 60)
    
    if args.all or (not args.dataset):
        # Load config and create all datasets
        try:
            config = load_config(args.config)
            create_all_datasets(config)
        except FileNotFoundError:
            logger.warning(f"Config not found: {args.config}, using defaults")
            for dataset_name in ["pg19", "cnn_dailymail", "wikitext"]:
                create_dataset(
                    dataset_name=dataset_name,
                    num_samples=args.num_samples,
                    token_length=args.token_length,
                    output_dir=args.output_dir,
                    seed=args.seed
                )
    else:
        # Create specific dataset
        create_dataset(
            dataset_name=args.dataset,
            num_samples=args.num_samples,
            token_length=args.token_length,
            output_dir=args.output_dir,
            seed=args.seed
        )
    
    logger.info("Dataset creation complete!")


if __name__ == "__main__":
    main()
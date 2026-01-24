"""
End-to-end pipeline script for PSS Watermark Detection.

Usage:
    python scripts/run_pipeline.py --config configs/experiment_config.yaml
    python scripts/run_pipeline.py --dataset pg19 --llm llama-3-8b
    python scripts/run_pipeline.py --skip-generation  # Skip to detection
"""

import argparse
import logging
import sys
import subprocess
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)


def run_step(step_name: str, command: list, dry_run: bool = False) -> bool:
    """
    Run a pipeline step.

    Args:
        step_name: Name of the step
        command: Command to run
        dry_run: If True, just print command

    Returns:
        True if successful, False otherwise
    """
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Step: {step_name}")
    logger.info(f"{'=' * 60}")

    cmd_str = " ".join(command)
    logger.info(f"Command: {cmd_str}")

    if dry_run:
        logger.info("[DRY RUN] Skipping execution")
        return True

    try:
        with timer(step_name):
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True
            )
        logger.info(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Step failed: {step_name}")
        logger.error(f"Error: {e.stderr}")
        return False


def run_pipeline(
        config_path: str,
        dataset: str = "pg19",
        llm: str = "llama-3-8b",
        paraphraser: str = "mistral-7b",
        gamma: float = 0.25,
        iterations: int = 8,
        skip_generation: bool = False,
        skip_paraphrasing: bool = False,
        dry_run: bool = False,
        output_dir: str = "results"
) -> dict:
    """
    Run the complete pipeline.

    Args:
        config_path: Path to configuration file
        dataset: Dataset name
        llm: LLM for watermarking
        paraphraser: Paraphraser model
        gamma: Greenlist proportion
        iterations: Paraphrasing iterations
        skip_generation: Skip data generation steps
        skip_paraphrasing: Skip paraphrasing step
        dry_run: Just print commands without executing
        output_dir: Output directory

    Returns:
        Pipeline results
    """
    results = {
        "start_time": datetime.now().isoformat(),
        "config": {
            "dataset": dataset,
            "llm": llm,
            "paraphraser": paraphraser,
            "gamma": gamma,
            "iterations": iterations
        },
        "steps": {}
    }

    base_args = ["--dataset", dataset, "--config", config_path]

    # Step 1: Dataset Creation
    if not skip_generation:
        success = run_step(
            "1. Dataset Creation",
            ["python", "scripts/run_dataset_creation.py"] + base_args,
            dry_run=dry_run
        )
        results["steps"]["dataset_creation"] = success
        if not success and not dry_run:
            return results
    else:
        logger.info("Skipping dataset creation")

    # Step 2: Watermark Generation
    if not skip_generation:
        success = run_step(
            "2. Watermark Generation",
            [
                "python", "scripts/run_watermarking.py",
                "--llm", llm,
                "--gamma", str(gamma)
            ] + base_args,
            dry_run=dry_run
        )
        results["steps"]["watermarking"] = success
        if not success and not dry_run:
            return results
    else:
        logger.info("Skipping watermark generation")

    # Step 3: Iterative Paraphrasing
    if not skip_paraphrasing:
        success = run_step(
            "3. Iterative Paraphrasing",
            [
                "python", "scripts/run_paraphrasing.py",
                "--paraphraser", paraphraser,
                "--llm", llm,
                "--iterations", str(iterations)
            ] + base_args,
            dry_run=dry_run
        )
        results["steps"]["paraphrasing"] = success
        if not success and not dry_run:
            return results
    else:
        logger.info("Skipping paraphrasing")

    # Step 4: Detection (D-file extraction)
    success = run_step(
        "4. Detection (D-file Extraction)",
        [
            "python", "scripts/run_detection.py",
            "--llm", llm,
            "--gamma", str(gamma),
            "--output-dir", output_dir
        ] + base_args,
        dry_run=dry_run
    )
    results["steps"]["detection"] = success
    if not success and not dry_run:
        return results

    # Step 5: PSS Analysis
    success = run_step(
        "5. PSS Analysis",
        [
            "python", "scripts/run_pss_analysis.py",
            "--output-dir", output_dir
        ] + base_args,
        dry_run=dry_run
    )
    results["steps"]["pss_analysis"] = success
    if not success and not dry_run:
        return results

    # Step 6: Classification
    success = run_step(
        "6. Classification",
        [
            "python", "scripts/run_classification.py",
            "--output-dir", output_dir,
            "--by-depth",
            "--tpr-fpr"
        ] + base_args,
        dry_run=dry_run
    )
    results["steps"]["classification"] = success

    results["end_time"] = datetime.now().isoformat()
    results["success"] = all(results["steps"].values())

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete PSS watermark detection pipeline"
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
        help="LLM for watermarking"
    )
    parser.add_argument(
        "--paraphraser",
        type=str,
        default="mistral-7b",
        help="Paraphraser model"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.25,
        help="Greenlist proportion"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=8,
        help="Paraphrasing iterations"
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip dataset creation and watermarking"
    )
    parser.add_argument(
        "--skip-paraphrasing",
        action="store_true",
        help="Skip paraphrasing step"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing"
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
    logger.info("PSS Watermark Detection - Full Pipeline")
    logger.info("=" * 60)
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"LLM: {args.llm}")
    logger.info(f"Paraphraser: {args.paraphraser}")
    logger.info(f"Gamma: {args.gamma}")
    logger.info(f"Iterations: {args.iterations}")

    # Run pipeline
    results = run_pipeline(
        config_path=args.config,
        dataset=args.dataset,
        llm=args.llm,
        paraphraser=args.paraphraser,
        gamma=args.gamma,
        iterations=args.iterations,
        skip_generation=args.skip_generation,
        skip_paraphrasing=args.skip_paraphrasing,
        dry_run=args.dry_run,
        output_dir=args.output_dir
    )

    # Save results
    output_path = Path(args.output_dir) / args.dataset / "pipeline_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Pipeline Summary")
    logger.info("=" * 60)
    for step, success in results["steps"].items():
        status = "✓" if success else "✗"
        logger.info(f"  {status} {step}")

    if results.get("success"):
        logger.info("\nPipeline completed successfully!")
    else:
        logger.error("\nPipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
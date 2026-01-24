"""
Usage:
    python scripts/run_all_experiments.py --config configs/experiment_config.yaml
    python scripts/run_all_experiments.py --quick  # Quick test run
    python scripts/run_all_experiments.py --experiments main cross_domain baselines
"""

import argparse
import logging
import sys
import subprocess
from pathlib import Path
from datetime import datetime
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed, setup_logging, load_config, save_results, timer

logger = logging.getLogger(__name__)

# =============================================================================
# Experiment Definitions
# =============================================================================

EXPERIMENTS = {
    "main": {
        "name": "Main Results (Table 1)",
        "description": "Primary PSS results on PG-19 with Llama-3-8B + Mistral-7B",
        "datasets": ["pg19"],
        "llms": ["llama-3-8b"],
        "paraphrasers": ["mistral-7b"],
        "gammas": [0.25],
    },
    "multi_dataset": {
        "name": "Multi-Dataset (Table 2)",
        "description": "Results across PG-19, CNN/DailyMail, WikiText",
        "datasets": ["pg19", "cnn_dailymail", "wikitext"],
        "llms": ["llama-3-8b"],
        "paraphrasers": ["mistral-7b"],
        "gammas": [0.25],
    },
    "cross_domain": {
        "name": "Cross-Domain Transfer (Table 3)",
        "description": "Train on one dataset, test on another",
        "type": "cross_domain",
        "datasets": ["pg19", "cnn_dailymail", "wikitext"],
    },
    "baselines": {
        "name": "Baseline Comparison (Table 4)",
        "description": "Compare PSS with DeepTextMark, Binoculars, RADAR",
        "type": "baselines",
        "datasets": ["pg19"],
    },
    "multi_llm": {
        "name": "Cross-LLM (Table 5)",
        "description": "Results with different watermarking LLMs",
        "datasets": ["pg19"],
        "llms": ["llama-2-7b", "llama-3-8b", "qwen2-7b"],
        "paraphrasers": ["mistral-7b"],
        "gammas": [0.25],
    },
    "multi_paraphraser": {
        "name": "Cross-Paraphraser (Table 6)",
        "description": "Results with different paraphrasers",
        "datasets": ["pg19"],
        "llms": ["llama-3-8b"],
        "paraphrasers": ["mistral-7b", "qwen2-7b", "gemma-7b"],
        "gammas": [0.25],
    },
    "watermark_schemes": {
        "name": "Watermark Scheme Ablation (Table 7)",
        "description": "Compare γ=0.25 vs γ=0.50",
        "datasets": ["pg19"],
        "llms": ["llama-3-8b"],
        "paraphrasers": ["mistral-7b"],
        "gammas": [0.25, 0.50],
    },
    "universal_classifier": {
        "name": "Universal Classifier (Table 8)",
        "description": "Train once, test on multiple configurations",
        "type": "universal",
    },
}

QUICK_EXPERIMENTS = ["main"]


def run_command(command: list, description: str) -> bool:
    """Run a command and return success status."""
    logger.info(f"Running: {description}")
    logger.debug(f"Command: {' '.join(command)}")

    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True
        )
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Command failed: {e.stderr}")
        return False


def run_pipeline_experiment(
        dataset: str,
        llm: str,
        paraphraser: str,
        gamma: float,
        config_path: str,
        output_dir: str
) -> bool:
    """Run full pipeline for a single configuration."""
    logger.info(f"\nConfiguration: dataset={dataset}, llm={llm}, "
                f"paraphraser={paraphraser}, gamma={gamma}")

    return run_command(
        [
            "python", "scripts/run_pipeline.py",
            "--config", config_path,
            "--dataset", dataset,
            "--llm", llm,
            "--paraphraser", paraphraser,
            "--gamma", str(gamma),
            "--output-dir", output_dir
        ],
        f"Pipeline: {dataset}/{llm}/{paraphraser}/γ={gamma}"
    )


def run_standard_experiment(
        exp_config: dict,
        config_path: str,
        output_dir: str
) -> dict:
    """Run a standard experiment with multiple configurations."""
    results = {"success": True, "configs": []}

    for dataset in exp_config.get("datasets", ["pg19"]):
        for llm in exp_config.get("llms", ["llama-3-8b"]):
            for paraphraser in exp_config.get("paraphrasers", ["mistral-7b"]):
                for gamma in exp_config.get("gammas", [0.25]):
                    success = run_pipeline_experiment(
                        dataset=dataset,
                        llm=llm,
                        paraphraser=paraphraser,
                        gamma=gamma,
                        config_path=config_path,
                        output_dir=output_dir
                    )

                    results["configs"].append({
                        "dataset": dataset,
                        "llm": llm,
                        "paraphraser": paraphraser,
                        "gamma": gamma,
                        "success": success
                    })

                    if not success:
                        results["success"] = False

    return results


def run_cross_domain_experiment(
        exp_config: dict,
        config_path: str,
        output_dir: str
) -> dict:
    """Run cross-domain evaluation experiment."""
    logger.info("\nRunning cross-domain evaluation...")

    datasets = exp_config.get("datasets", ["pg19", "cnn_dailymail", "wikitext"])

    success = run_command(
        [
            "python", "scripts/run_cross_domain.py",
            "--config", config_path,
            "--all-pairs",
            "--datasets"] + datasets + [
            "--output-dir", output_dir
        ],
        "Cross-domain evaluation"
    )

    return {"success": success, "type": "cross_domain"}


def run_baselines_experiment(
        exp_config: dict,
        config_path: str,
        output_dir: str
) -> dict:
    """Run baseline comparison experiment."""
    logger.info("\nRunning baseline comparison...")

    results = {"success": True, "datasets": {}}

    for dataset in exp_config.get("datasets", ["pg19"]):
        success = run_command(
            [
                "python", "scripts/run_baselines.py",
                "--config", config_path,
                "--dataset", dataset,
                "--all",
                "--compare-pss",
                "--output-dir", output_dir
            ],
            f"Baselines on {dataset}"
        )

        results["datasets"][dataset] = success
        if not success:
            results["success"] = False

    return results


def run_universal_classifier_experiment(
        exp_config: dict,
        config_path: str,
        output_dir: str
) -> dict:
    """Run universal classifier experiment."""
    logger.info("\nRunning universal classifier evaluation...")

    success = run_command(
        [
            "python", "scripts/run_cross_domain.py",
            "--config", config_path,
            "--universal",
            "--output-dir", output_dir
        ],
        "Universal classifier"
    )

    return {"success": success, "type": "universal"}


def run_experiment(
        exp_name: str,
        exp_config: dict,
        config_path: str,
        output_dir: str
) -> dict:
    """Run a single experiment based on its type."""
    exp_type = exp_config.get("type", "standard")

    logger.info(f"\n{'=' * 60}")
    logger.info(f"Experiment: {exp_config['name']}")
    logger.info(f"Description: {exp_config['description']}")
    logger.info(f"{'=' * 60}")

    if exp_type == "cross_domain":
        return run_cross_domain_experiment(exp_config, config_path, output_dir)
    elif exp_type == "baselines":
        return run_baselines_experiment(exp_config, config_path, output_dir)
    elif exp_type == "universal":
        return run_universal_classifier_experiment(exp_config, config_path, output_dir)
    else:
        return run_standard_experiment(exp_config, config_path, output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Run all ICML 2026 experiments"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--experiments",
        type=str,
        nargs="+",
        default=None,
        help=f"Experiments to run. Available: {list(EXPERIMENTS.keys())}"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test run (main experiment only)"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available experiments"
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

    # List experiments
    if args.list:
        print("\nAvailable Experiments:")
        print("=" * 60)
        for name, config in EXPERIMENTS.items():
            print(f"\n{name}:")
            print(f"  Name: {config['name']}")
            print(f"  Description: {config['description']}")
        return

    logger.info("=" * 60)
    logger.info("PSS Watermark Detection - ICML 2026 Experiments")
    logger.info("=" * 60)

    # Determine which experiments to run
    if args.quick:
        experiments_to_run = QUICK_EXPERIMENTS
    elif args.experiments:
        experiments_to_run = args.experiments
    else:
        experiments_to_run = list(EXPERIMENTS.keys())

    logger.info(f"Experiments to run: {experiments_to_run}")

    # Validate experiments
    for exp in experiments_to_run:
        if exp not in EXPERIMENTS:
            logger.error(f"Unknown experiment: {exp}")
            logger.error(f"Available: {list(EXPERIMENTS.keys())}")
            sys.exit(1)

    # Run experiments
    all_results = {
        "start_time": datetime.now().isoformat(),
        "experiments": {}
    }

    for exp_name in experiments_to_run:
        exp_config = EXPERIMENTS[exp_name]

        with timer(f"Experiment: {exp_name}"):
            results = run_experiment(
                exp_name=exp_name,
                exp_config=exp_config,
                config_path=args.config,
                output_dir=args.output_dir
            )

        all_results["experiments"][exp_name] = {
            "name": exp_config["name"],
            "results": results
        }

    all_results["end_time"] = datetime.now().isoformat()

    # Save results
    output_path = Path(args.output_dir) / "all_experiments_results.json"
    save_results(all_results, output_path)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Experiment Summary")
    logger.info("=" * 60)

    all_success = True
    for exp_name, exp_results in all_results["experiments"].items():
        success = exp_results["results"].get("success", False)
        status = "✓" if success else "✗"
        logger.info(f"  {status} {exp_name}: {exp_results['name']}")
        if not success:
            all_success = False

    if all_success:
        logger.info("\n🎉 All experiments completed successfully!")
    else:
        logger.warning("\n⚠️  Some experiments failed. Check logs for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
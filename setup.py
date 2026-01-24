#!/usr/bin/env python3
# =============================================================================
# PSS Watermark Detection - Setup
# =============================================================================
# Package installation script
# Install with: pip install -e .
# =============================================================================

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")
else:
    long_description = "PSS Watermark Detection - Stability-Aware Feature Design for Robust Watermark Detection"

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
if requirements_path.exists():
    requirements = []
    with open(requirements_path, "r") as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if line and not line.startswith("#") and not line.startswith("-"):
                # Remove version specifiers for setup.py install_requires
                # (they're handled by requirements.txt for exact versions)
                pkg = line.split(">=")[0].split("==")[0].split("<")[0].strip()
                if pkg:
                    requirements.append(line)
else:
    requirements = [
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "xgboost>=2.0.0",
        "scikit-learn>=1.3.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.11.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "datasets>=2.16.0",
    ]

setup(
    name="pss-watermark-detection",
    description="Stability-Aware Feature Design for Robust Watermark Detection in Machine-Generated Text",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(where=".", exclude=["tests", "tests.*", "scripts", "slurm"]),
    package_dir={"": "."},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    keywords=[
        "watermark detection",
        "machine-generated text",
        "AI detection",
        "NLP",
        "large language models",
        "text classification",
        "paraphrase detection",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "xgboost>=2.0.0",
        "scikit-learn>=1.3.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.11.0",
        "tqdm>=4.66.0",
        "pyyaml>=6.0",
        "datasets>=2.16.0",
        "huggingface-hub>=0.20.0",
        "sentence-transformers>=2.2.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "visualization": [
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "jupyterlab>=4.0.0",
            "ipywidgets>=8.0.0",
        ],
        "all": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
            "jupyter>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "pss-detect=scripts.run_detection:main",
            "pss-train=scripts.run_pss_analysis:main",
            "pss-pipeline=scripts.run_pipeline:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
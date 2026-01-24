#!/bin/bash
# =============================================================================
# PSS Watermark Detection - Environment Setup
# =============================================================================
# Script to set up the conda environment and download required models
#
# Usage:
#   ./slurm/setup_env.sh           # Full setup
#   ./slurm/setup_env.sh --env     # Create environment only
#   ./slurm/setup_env.sh --models  # Download models only
# =============================================================================

set -e

# =============================================================================
# Configuration
# =============================================================================

ENV_NAME="pss-watermark"
PYTHON_VERSION="3.10"
SCRATCH_DIR="/scratch/${USER}"
CACHE_DIR="${SCRATCH_DIR}/hf_cache"

# Parse arguments
SETUP_ENV=1
SETUP_MODELS=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --env)
            SETUP_MODELS=0
            shift
            ;;
        --models)
            SETUP_ENV=0
            shift
            ;;
        --help)
            echo "Usage: $0 [--env] [--models]"
            echo "  --env     Create conda environment only"
            echo "  --models  Download models only"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=============================================="
echo "PSS Watermark Detection - Environment Setup"
echo "=============================================="

# =============================================================================
# Load Modules
# =============================================================================

echo ""
echo "Loading modules..."
module purge
module load gnu10
module load python
module load cuda/12.1

# =============================================================================
# Create Conda Environment
# =============================================================================

if [ ${SETUP_ENV} -eq 1 ]; then
    echo ""
    echo "=== Setting up Conda Environment ==="

    # Check if environment exists
    if conda env list | grep -q "^${ENV_NAME} "; then
        echo "Environment '${ENV_NAME}' already exists."
        read -p "Do you want to recreate it? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            conda env remove -n ${ENV_NAME}
        else
            echo "Skipping environment creation."
            SETUP_ENV=0
        fi
    fi

    if [ ${SETUP_ENV} -eq 1 ]; then
        echo "Creating conda environment: ${ENV_NAME}"

        # Create environment
        conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y

        # Activate environment
        source ~/.bashrc
        conda activate ${ENV_NAME}

        # Install PyTorch with CUDA support
        echo "Installing PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

        # Install requirements
        echo "Installing requirements..."
        pip install -r requirements.txt

        # Install project in development mode
        echo "Installing project..."
        pip install -e .

        echo "Conda environment setup complete!"
    fi
fi

# =============================================================================
# Create Cache Directories
# =============================================================================

echo ""
echo "=== Setting up Cache Directories ==="

mkdir -p ${CACHE_DIR}
mkdir -p ${SCRATCH_DIR}/torch_cache

echo "Cache directory: ${CACHE_DIR}"

# Set environment variables
export TRANSFORMERS_CACHE="${CACHE_DIR}"
export HF_HOME="${CACHE_DIR}"
export TORCH_HOME="${SCRATCH_DIR}/torch_cache"

# =============================================================================
# Download Models
# =============================================================================

if [ ${SETUP_MODELS} -eq 1 ]; then
    echo ""
    echo "=== Downloading Models ==="

    # Activate environment
    source ~/.bashrc
    conda activate ${ENV_NAME}

    # Check for HuggingFace token
    if [ -z "${HF_TOKEN}" ]; then
        echo "Warning: HF_TOKEN not set. Some models may require authentication."
        echo "Set with: export HF_TOKEN=your_token"
    fi

    # Download models using Python
    python << 'EOF'
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login

# Login if token available
hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)
    print("Logged in to HuggingFace Hub")

# Models to download
models = {
    "tokenizers": [
        "meta-llama/Meta-Llama-3-8B",
        "Qwen/Qwen2-7B",
        "mistralai/Mistral-7B-Instruct-v0.2",
    ],
    "sentence_transformers": [
        "sentence-transformers/all-MiniLM-L6-v2",
    ],
}

print("\nDownloading tokenizers...")
for model_id in models["tokenizers"]:
    try:
        print(f"  Downloading: {model_id}")
        AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        print(f"  ✓ {model_id}")
    except Exception as e:
        print(f"  ✗ {model_id}: {e}")

print("\nDownloading sentence transformers...")
from sentence_transformers import SentenceTransformer
for model_id in models["sentence_transformers"]:
    try:
        print(f"  Downloading: {model_id}")
        SentenceTransformer(model_id)
        print(f"  ✓ {model_id}")
    except Exception as e:
        print(f"  ✗ {model_id}: {e}")

print("\nModel download complete!")
print("Note: Full LLM weights will be downloaded on first use.")
EOF

fi

# =============================================================================
# Create Directory Structure
# =============================================================================

echo ""
echo "=== Creating Directory Structure ==="

mkdir -p data/{pg19,cnn_dailymail,wikitext}
mkdir -p results
mkdir -p logs/slurm
mkdir -p figures

echo "Directory structure created."

# =============================================================================
# Verify Setup
# =============================================================================

echo ""
echo "=== Verifying Setup ==="

# Activate environment
source ~/.bashrc
conda activate ${ENV_NAME}

# Check Python
echo "Python: $(which python)"
echo "Python version: $(python --version)"

# Check PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"

# Check key packages
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import xgboost; print(f'XGBoost: {xgboost.__version__}')"
python -c "import sklearn; print(f'Scikit-learn: {sklearn.__version__}')"

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "To activate the environment:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "To run experiments:"
echo "  sbatch slurm/run_experiment.sh"
echo "  sbatch slurm/run_all.sh"
echo ""
echo "Environment variables to set in your ~/.bashrc:"
echo "  export TRANSFORMERS_CACHE=${CACHE_DIR}"
echo "  export HF_HOME=${CACHE_DIR}"
echo "  export TORCH_HOME=${SCRATCH_DIR}/torch_cache"
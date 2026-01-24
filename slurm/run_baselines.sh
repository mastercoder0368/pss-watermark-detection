#!/bin/bash
#SBATCH --job-name=pss-baselines
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00

# =============================================================================
# Configuration
# =============================================================================

# Dataset to evaluate
DATASET=${DATASET:-pg19}

# Baselines to run (space-separated)
BASELINES=${BASELINES:-"deeptextmark binoculars radar"}

# Paraphrase depth for evaluation
DEPTH=${DEPTH:-0}

# =============================================================================
# Environment Setup
# =============================================================================

echo "=============================================="
echo "PSS Baseline Comparison"
echo "=============================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Dataset: ${DATASET}"
echo "Baselines: ${BASELINES}"
echo "Depth: ${DEPTH}"
echo "Start Time: $(date)"
echo "=============================================="

# Create log directory
mkdir -p logs/slurm

# Load modules
module purge
module load gnu10
module load python
module load cuda/12.1

# Activate environment
source ~/.bashrc
conda activate pss-watermark

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export TRANSFORMERS_CACHE="/scratch/${USER}/hf_cache"
export HF_HOME="/scratch/${USER}/hf_cache"

# Change to project directory
cd ${SLURM_SUBMIT_DIR}

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# =============================================================================
# Run Baseline Evaluation
# =============================================================================

echo "Running baseline evaluation..."

python scripts/run_baselines.py \
    --config configs/experiment_config.yaml \
    --dataset ${DATASET} \
    --depth ${DEPTH} \
    --all \
    --compare-pss \
    --output-dir results

EXIT_STATUS=$?

# =============================================================================
# Summary
# =============================================================================

echo ""
echo "=============================================="
echo "Baseline Evaluation Complete"
echo "=============================================="
echo "Exit Status: ${EXIT_STATUS}"
echo "End Time: $(date)"
echo ""
echo "Results saved to:"
echo "  - results/baselines/${DATASET}/comparison.csv"
echo "  - results/baselines/${DATASET}/pss_vs_baselines.csv"

# Print comparison table if it exists
COMPARISON_FILE="results/baselines/${DATASET}/comparison.csv"
if [ -f "${COMPARISON_FILE}" ]; then
    echo ""
    echo "Comparison Results:"
    cat "${COMPARISON_FILE}"
fi

exit ${EXIT_STATUS}
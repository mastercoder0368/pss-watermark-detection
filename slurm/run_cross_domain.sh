#!/bin/bash
#SBATCH --job-name=pss-cross-domain
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

# =============================================================================
# Configuration
# =============================================================================

# Mode: all_pairs, universal, or both
MODE=${MODE:-both}

# Datasets for cross-domain evaluation
DATASETS=${DATASETS:-"pg19 cnn_dailymail wikitext"}

# =============================================================================
# Environment Setup
# =============================================================================

echo "=============================================="
echo "PSS Cross-Domain Evaluation"
echo "=============================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Mode: ${MODE}"
echo "Datasets: ${DATASETS}"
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

# =============================================================================
# Run Evaluation
# =============================================================================

echo ""
echo "Running cross-domain evaluation..."

if [ "${MODE}" == "all_pairs" ] || [ "${MODE}" == "both" ]; then
    echo ""
    echo "=== All Pairs Evaluation ==="
    python scripts/run_cross_domain.py \
        --config configs/experiment_config.yaml \
        --all-pairs \
        --datasets ${DATASETS} \
        --output-dir results
fi

if [ "${MODE}" == "universal" ] || [ "${MODE}" == "both" ]; then
    echo ""
    echo "=== Universal Classifier Evaluation ==="
    python scripts/run_cross_domain.py \
        --config configs/experiment_config.yaml \
        --universal \
        --output-dir results
fi

EXIT_STATUS=$?

echo ""
echo "=============================================="
echo "Cross-Domain Evaluation Complete"
echo "=============================================="
echo "Exit Status: ${EXIT_STATUS}"
echo "End Time: $(date)"
echo ""
echo "Results saved to:"
echo "  - results/cross_domain/all_pairs.csv"
echo "  - results/cross_domain/auc_matrix.csv"
echo "  - results/universal_classifier/results.json"

exit ${EXIT_STATUS}
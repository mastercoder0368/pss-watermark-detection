#!/bin/bash
#SBATCH --job-name=pss-data
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

# =============================================================================
# Configuration
# =============================================================================

# Dataset: pg19, cnn_dailymail, wikitext, or all
DATASET=${DATASET:-all}

# Number of samples
NUM_SAMPLES=${NUM_SAMPLES:-1000}

# Token length
TOKEN_LENGTH=${TOKEN_LENGTH:-1500}

# =============================================================================
# Environment Setup
# =============================================================================

echo "=============================================="
echo "PSS Dataset Creation"
echo "=============================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Dataset: ${DATASET}"
echo "Samples: ${NUM_SAMPLES}"
echo "Token Length: ${TOKEN_LENGTH}"
echo "Start Time: $(date)"
echo "=============================================="

# Create log directory
mkdir -p logs/slurm

# Load modules
module purge
module load gnu10
module load python

# Activate environment
source ~/.bashrc
conda activate pss-watermark

# Set environment variables
export TRANSFORMERS_CACHE="/scratch/${USER}/hf_cache"
export HF_HOME="/scratch/${USER}/hf_cache"

# Change to project directory
cd ${SLURM_SUBMIT_DIR}

# =============================================================================
# Run Dataset Creation
# =============================================================================

echo ""
echo "Creating datasets..."

if [ "${DATASET}" == "all" ]; then
    python scripts/run_dataset_creation.py \
        --config configs/experiment_config.yaml \
        --all \
        --num-samples ${NUM_SAMPLES} \
        --token-length ${TOKEN_LENGTH}
else
    python scripts/run_dataset_creation.py \
        --config configs/experiment_config.yaml \
        --dataset ${DATASET} \
        --num-samples ${NUM_SAMPLES} \
        --token-length ${TOKEN_LENGTH}
fi

EXIT_STATUS=$?

# =============================================================================
# Summary
# =============================================================================

echo ""
echo "=============================================="
echo "Dataset Creation Complete"
echo "=============================================="
echo "Exit Status: ${EXIT_STATUS}"
echo "End Time: $(date)"
echo ""
echo "Datasets saved to: data/"

# List created files
echo ""
echo "Created files:"
find data -name "*.csv" -type f 2>/dev/null | head -20

exit ${EXIT_STATUS}
#!/bin/bash
#SBATCH --job-name=pss-array
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --error=logs/slurm/%x_%A_%a.err
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2

# =============================================================================
# Configuration Arrays
# =============================================================================

# Array type: dataset, llm, paraphraser, gamma, or full_grid
ARRAY_TYPE=${ARRAY_TYPE:-dataset}

# Dataset array
DATASETS=("pg19" "cnn_dailymail" "wikitext")

# LLM array
LLMS=("llama-2-7b" "llama-3-8b" "qwen2-7b")

# Paraphraser array
PARAPHRASERS=("mistral-7b" "qwen2-7b" "gemma-7b")

# Gamma array
GAMMAS=("0.25" "0.50")

# Fixed parameters (used when sweeping other parameters)
FIXED_DATASET=${FIXED_DATASET:-pg19}
FIXED_LLM=${FIXED_LLM:-llama-3-8b}
FIXED_PARAPHRASER=${FIXED_PARAPHRASER:-mistral-7b}
FIXED_GAMMA=${FIXED_GAMMA:-0.25}

# =============================================================================
# Determine Configuration Based on Array Type
# =============================================================================

case ${ARRAY_TYPE} in
    "dataset")
        DATASET=${DATASETS[${SLURM_ARRAY_TASK_ID}]}
        LLM=${FIXED_LLM}
        PARAPHRASER=${FIXED_PARAPHRASER}
        GAMMA=${FIXED_GAMMA}
        ;;
    "llm")
        DATASET=${FIXED_DATASET}
        LLM=${LLMS[${SLURM_ARRAY_TASK_ID}]}
        PARAPHRASER=${FIXED_PARAPHRASER}
        GAMMA=${FIXED_GAMMA}
        ;;
    "paraphraser")
        DATASET=${FIXED_DATASET}
        LLM=${FIXED_LLM}
        PARAPHRASER=${PARAPHRASERS[${SLURM_ARRAY_TASK_ID}]}
        GAMMA=${FIXED_GAMMA}
        ;;
    "gamma")
        DATASET=${FIXED_DATASET}
        LLM=${FIXED_LLM}
        PARAPHRASER=${FIXED_PARAPHRASER}
        GAMMA=${GAMMAS[${SLURM_ARRAY_TASK_ID}]}
        ;;
    *)
        echo "Unknown array type: ${ARRAY_TYPE}"
        exit 1
        ;;
esac

# =============================================================================
# Environment Setup
# =============================================================================

echo "=============================================="
echo "PSS Watermark Detection - Array Job"
echo "=============================================="
echo "Job ID: ${SLURM_ARRAY_JOB_ID}"
echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Array Type: ${ARRAY_TYPE}"
echo "Configuration:"
echo "  Dataset: ${DATASET}"
echo "  LLM: ${LLM}"
echo "  Paraphraser: ${PARAPHRASER}"
echo "  Gamma: ${GAMMA}"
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
# Run Experiment
# =============================================================================

echo ""
echo "Starting experiment..."

python scripts/run_pipeline.py \
    --config configs/experiment_config.yaml \
    --dataset ${DATASET} \
    --llm ${LLM} \
    --paraphraser ${PARAPHRASER} \
    --gamma ${GAMMA} \
    --output-dir results

EXIT_STATUS=$?

echo ""
echo "=============================================="
echo "Array Task Complete"
echo "=============================================="
echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Exit Status: ${EXIT_STATUS}"
echo "End Time: $(date)"

exit ${EXIT_STATUS}
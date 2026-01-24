#!/bin/bash
#SBATCH --job-name=pss-watermark
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# =============================================================================
# Configuration (can be overridden via --export)
# =============================================================================

# Dataset: pg19, cnn_dailymail, wikitext
DATASET=${DATASET:-pg19}

# LLM for watermarking: llama-2-7b, llama-3-8b, qwen2-7b
LLM=${LLM:-llama-3-8b}

# Paraphraser: mistral-7b, qwen2-7b, gemma-7b
PARAPHRASER=${PARAPHRASER:-mistral-7b}

# Watermark parameters
GAMMA=${GAMMA:-0.25}
DELTA=${DELTA:-1.5}

# Paraphrasing iterations
ITERATIONS=${ITERATIONS:-8}

# Random seed
SEED=${SEED:-42}

# Skip flags (set to 1 to skip)
SKIP_GENERATION=${SKIP_GENERATION:-0}
SKIP_PARAPHRASING=${SKIP_PARAPHRASING:-0}

# =============================================================================
# Environment Setup
# =============================================================================

echo "=============================================="
echo "PSS Watermark Detection Experiment"
echo "=============================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start Time: $(date)"
echo "=============================================="
echo "Configuration:"
echo "  Dataset: ${DATASET}"
echo "  LLM: ${LLM}"
echo "  Paraphraser: ${PARAPHRASER}"
echo "  Gamma: ${GAMMA}"
echo "  Iterations: ${ITERATIONS}"
echo "=============================================="

# Create log directory
mkdir -p logs/slurm

# Load modules (adjust for your cluster)
module purge
module load gnu10
module load python
module load cuda/12.1

# Activate conda environment
source ~/.bashrc
conda activate pss-watermark

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export TRANSFORMERS_CACHE="/scratch/${USER}/hf_cache"
export HF_HOME="/scratch/${USER}/hf_cache"
export TORCH_HOME="/scratch/${USER}/torch_cache"

# Create cache directories
mkdir -p ${TRANSFORMERS_CACHE}
mkdir -p ${TORCH_HOME}

# Change to project directory
cd ${SLURM_SUBMIT_DIR}

# Print GPU info
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo ""

# =============================================================================
# Run Experiment
# =============================================================================

# Build command with optional skip flags
SKIP_FLAGS=""
if [ "${SKIP_GENERATION}" -eq 1 ]; then
    SKIP_FLAGS="${SKIP_FLAGS} --skip-generation"
fi
if [ "${SKIP_PARAPHRASING}" -eq 1 ]; then
    SKIP_FLAGS="${SKIP_FLAGS} --skip-paraphrasing"
fi

# Run the pipeline
echo "Starting pipeline..."
python scripts/run_pipeline.py \
    --config configs/experiment_config.yaml \
    --dataset ${DATASET} \
    --llm ${LLM} \
    --paraphraser ${PARAPHRASER} \
    --gamma ${GAMMA} \
    --iterations ${ITERATIONS} \
    --seed ${SEED} \
    --output-dir results \
    ${SKIP_FLAGS}

# Check exit status
EXIT_STATUS=$?

echo ""
echo "=============================================="
echo "Job Summary"
echo "=============================================="
echo "Exit Status: ${EXIT_STATUS}"
echo "End Time: $(date)"

# Print resource usage
if command -v sacct &> /dev/null; then
    echo ""
    echo "Resource Usage:"
    sacct -j ${SLURM_JOB_ID} --format=JobID,Elapsed,MaxRSS,MaxVMSize,State
fi

exit ${EXIT_STATUS}
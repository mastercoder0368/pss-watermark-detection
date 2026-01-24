#!/bin/bash
set -e

# =============================================================================
# Configuration
# =============================================================================

# Parse arguments
DRY_RUN=0
QUICK=0
EXPERIMENT_SET="all"

while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --quick)
            QUICK=1
            EXPERIMENT_SET="quick"
            shift
            ;;
        --main)
            EXPERIMENT_SET="main"
            shift
            ;;
        --cross-domain)
            EXPERIMENT_SET="cross_domain"
            shift
            ;;
        --baselines)
            EXPERIMENT_SET="baselines"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--dry-run] [--quick] [--main] [--cross-domain] [--baselines]"
            exit 1
            ;;
    esac
done

# Experiment definitions
DATASETS=("pg19" "cnn_dailymail" "wikitext")
LLMS=("llama-3-8b" "qwen2-7b")
PARAPHRASERS=("mistral-7b" "qwen2-7b" "gemma-7b")
GAMMAS=("0.25" "0.50")

# Create log directory
mkdir -p logs/slurm
mkdir -p logs/jobs

# Job tracking file
JOB_LOG="logs/jobs/submitted_$(date +%Y%m%d_%H%M%S).txt"

echo "=============================================="
echo "PSS Watermark Detection - Job Submission"
echo "=============================================="
echo "Experiment Set: ${EXPERIMENT_SET}"
echo "Dry Run: ${DRY_RUN}"
echo "Job Log: ${JOB_LOG}"
echo "=============================================="

# =============================================================================
# Helper Functions
# =============================================================================

submit_job() {
    local job_name=$1
    local script=$2
    local exports=$3
    local dependency=$4

    local cmd="sbatch"

    if [ -n "${dependency}" ]; then
        cmd="${cmd} --dependency=afterok:${dependency}"
    fi

    if [ -n "${exports}" ]; then
        cmd="${cmd} --export=ALL,${exports}"
    fi

    cmd="${cmd} --job-name=${job_name} ${script}"

    if [ ${DRY_RUN} -eq 1 ]; then
        echo "[DRY RUN] ${cmd}"
        echo "0"  # Return fake job ID
    else
        echo "Submitting: ${job_name}"
        job_id=$(${cmd} | awk '{print $4}')
        echo "${job_name}: ${job_id}" >> ${JOB_LOG}
        echo "${job_id}"
    fi
}

# =============================================================================
# Main Experiments (Table 1 - Primary Results)
# =============================================================================

submit_main_experiments() {
    echo ""
    echo "=== Main Experiments (Table 1) ==="

    local job_ids=()

    # Primary configuration: PG-19 + Llama-3-8B + Mistral-7B
    job_id=$(submit_job \
        "pss-main-pg19" \
        "slurm/run_experiment.sh" \
        "DATASET=pg19,LLM=llama-3-8b,PARAPHRASER=mistral-7b,GAMMA=0.25")
    job_ids+=("${job_id}")

    echo "Main experiment job IDs: ${job_ids[@]}"
    echo "${job_ids[@]}"
}

# =============================================================================
# Multi-Dataset Experiments (Table 2)
# =============================================================================

submit_multi_dataset_experiments() {
    echo ""
    echo "=== Multi-Dataset Experiments (Table 2) ==="

    local job_ids=()

    for dataset in "${DATASETS[@]}"; do
        job_id=$(submit_job \
            "pss-${dataset}" \
            "slurm/run_experiment.sh" \
            "DATASET=${dataset},LLM=llama-3-8b,PARAPHRASER=mistral-7b,GAMMA=0.25")
        job_ids+=("${job_id}")
    done

    echo "Multi-dataset job IDs: ${job_ids[@]}"
    echo "${job_ids[@]}"
}

# =============================================================================
# Cross-Domain Experiments (Table 3)
# =============================================================================

submit_cross_domain_experiments() {
    echo ""
    echo "=== Cross-Domain Experiments (Table 3) ==="

    local dependency=$1

    # Cross-domain evaluation (runs after all datasets are complete)
    job_id=$(submit_job \
        "pss-cross-domain" \
        "slurm/run_cross_domain.sh" \
        "" \
        "${dependency}")

    echo "Cross-domain job ID: ${job_id}"
    echo "${job_id}"
}

# =============================================================================
# Multi-LLM Experiments (Table 5)
# =============================================================================

submit_multi_llm_experiments() {
    echo ""
    echo "=== Multi-LLM Experiments (Table 5) ==="

    local job_ids=()

    for llm in "${LLMS[@]}"; do
        job_id=$(submit_job \
            "pss-llm-${llm}" \
            "slurm/run_experiment.sh" \
            "DATASET=pg19,LLM=${llm},PARAPHRASER=mistral-7b,GAMMA=0.25")
        job_ids+=("${job_id}")
    done

    echo "Multi-LLM job IDs: ${job_ids[@]}"
    echo "${job_ids[@]}"
}

# =============================================================================
# Multi-Paraphraser Experiments (Table 6)
# =============================================================================

submit_multi_paraphraser_experiments() {
    echo ""
    echo "=== Multi-Paraphraser Experiments (Table 6) ==="

    local job_ids=()

    for paraphraser in "${PARAPHRASERS[@]}"; do
        job_id=$(submit_job \
            "pss-para-${paraphraser}" \
            "slurm/run_experiment.sh" \
            "DATASET=pg19,LLM=llama-3-8b,PARAPHRASER=${paraphraser},GAMMA=0.25")
        job_ids+=("${job_id}")
    done

    echo "Multi-paraphraser job IDs: ${job_ids[@]}"
    echo "${job_ids[@]}"
}

# =============================================================================
# Watermark Scheme Ablation (Table 7)
# =============================================================================

submit_watermark_ablation_experiments() {
    echo ""
    echo "=== Watermark Scheme Ablation (Table 7) ==="

    local job_ids=()

    for gamma in "${GAMMAS[@]}"; do
        job_id=$(submit_job \
            "pss-gamma-${gamma}" \
            "slurm/run_experiment.sh" \
            "DATASET=pg19,LLM=llama-3-8b,PARAPHRASER=mistral-7b,GAMMA=${gamma}")
        job_ids+=("${job_id}")
    done

    echo "Watermark ablation job IDs: ${job_ids[@]}"
    echo "${job_ids[@]}"
}

# =============================================================================
# Baseline Comparison (Table 4)
# =============================================================================

submit_baseline_experiments() {
    echo ""
    echo "=== Baseline Experiments (Table 4) ==="

    local dependency=$1

    job_id=$(submit_job \
        "pss-baselines" \
        "slurm/run_baselines.sh" \
        "" \
        "${dependency}")

    echo "Baseline job ID: ${job_id}"
    echo "${job_id}"
}

# =============================================================================
# Run Experiments Based on Selection
# =============================================================================

run_selected_experiments() {
    case ${EXPERIMENT_SET} in
        "quick")
            submit_main_experiments
            ;;
        "main")
            submit_main_experiments
            ;;
        "cross_domain")
            submit_cross_domain_experiments
            ;;
        "baselines")
            submit_baseline_experiments
            ;;
        "all")
            # Submit all experiments with dependencies

            # Stage 1: Main experiments (can run in parallel)
            main_ids=$(submit_main_experiments)
            dataset_ids=$(submit_multi_dataset_experiments)
            llm_ids=$(submit_multi_llm_experiments)
            para_ids=$(submit_multi_paraphraser_experiments)
            gamma_ids=$(submit_watermark_ablation_experiments)

            # Combine all Stage 1 job IDs for dependency
            all_stage1_ids=$(echo "${dataset_ids}" | tr ' ' ':')

            # Stage 2: Cross-domain (depends on multi-dataset)
            cross_domain_id=$(submit_cross_domain_experiments "${all_stage1_ids}")

            # Stage 3: Baselines (depends on main)
            main_id=$(echo "${main_ids}" | awk '{print $1}')
            baseline_id=$(submit_baseline_experiments "${main_id}")
            ;;
    esac
}

# =============================================================================
# Main Execution
# =============================================================================

echo ""
run_selected_experiments

echo ""
echo "=============================================="
echo "Submission Complete"
echo "=============================================="
echo "Check job status with: squeue -u ${USER}"
echo "Job log: ${JOB_LOG}"
echo ""

if [ ${DRY_RUN} -eq 0 ]; then
    echo "Submitted jobs:"
    cat ${JOB_LOG}
fi
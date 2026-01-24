#!/bin/bash
# =============================================================================
# PSS Watermark Detection - Job Utilities
# =============================================================================
# Utility functions for managing SLURM jobs
#
# Usage:
#   source slurm/job_utils.sh
#   pss_status              # Show job status
#   pss_logs <job_id>       # View job logs
#   pss_cancel_all          # Cancel all PSS jobs
# =============================================================================

# =============================================================================
# Configuration
# =============================================================================

PSS_JOB_PREFIX="pss-"

# =============================================================================
# Utility Functions
# =============================================================================

# Show status of all PSS jobs
pss_status() {
    echo "=============================================="
    echo "PSS Job Status"
    echo "=============================================="
    squeue -u ${USER} -n "${PSS_JOB_PREFIX}*" -o "%.10i %.20j %.8T %.10M %.6D %R"
    echo ""
    echo "Queue Summary:"
    squeue -u ${USER} | grep "${PSS_JOB_PREFIX}" | awk '{print $5}' | sort | uniq -c
}

# Show detailed info for a specific job
pss_job_info() {
    local job_id=$1
    if [ -z "${job_id}" ]; then
        echo "Usage: pss_job_info <job_id>"
        return 1
    fi

    echo "=============================================="
    echo "Job Info: ${job_id}"
    echo "=============================================="
    scontrol show job ${job_id}
}

# View logs for a job
pss_logs() {
    local job_id=$1
    if [ -z "${job_id}" ]; then
        echo "Usage: pss_logs <job_id>"
        return 1
    fi

    local log_file="logs/slurm/*_${job_id}.out"
    local err_file="logs/slurm/*_${job_id}.err"

    echo "=============================================="
    echo "Logs for Job: ${job_id}"
    echo "=============================================="

    if ls ${log_file} 1> /dev/null 2>&1; then
        echo "=== STDOUT ==="
        tail -50 ${log_file}
    else
        echo "No stdout log found"
    fi

    echo ""

    if ls ${err_file} 1> /dev/null 2>&1; then
        echo "=== STDERR ==="
        tail -20 ${err_file}
    else
        echo "No stderr log found"
    fi
}

# Follow logs in real-time
pss_follow() {
    local job_id=$1
    if [ -z "${job_id}" ]; then
        echo "Usage: pss_follow <job_id>"
        return 1
    fi

    local log_file=$(ls logs/slurm/*_${job_id}.out 2>/dev/null | head -1)

    if [ -n "${log_file}" ]; then
        echo "Following: ${log_file}"
        echo "Press Ctrl+C to stop"
        tail -f ${log_file}
    else
        echo "Log file not found for job ${job_id}"
    fi
}

# Cancel all PSS jobs
pss_cancel_all() {
    echo "Cancelling all PSS jobs..."
    scancel -u ${USER} -n "${PSS_JOB_PREFIX}*"
    echo "Done."
}

# Cancel a specific job
pss_cancel() {
    local job_id=$1
    if [ -z "${job_id}" ]; then
        echo "Usage: pss_cancel <job_id>"
        return 1
    fi

    echo "Cancelling job ${job_id}..."
    scancel ${job_id}
    echo "Done."
}

# Show completed jobs
pss_completed() {
    local days=${1:-1}
    echo "=============================================="
    echo "Completed PSS Jobs (last ${days} days)"
    echo "=============================================="
    sacct -u ${USER} -S $(date -d "-${days} days" +%Y-%m-%d) \
        --format=JobID,JobName,Elapsed,State,ExitCode \
        | grep "${PSS_JOB_PREFIX}"
}

# Show resource usage for a job
pss_usage() {
    local job_id=$1
    if [ -z "${job_id}" ]; then
        echo "Usage: pss_usage <job_id>"
        return 1
    fi

    echo "=============================================="
    echo "Resource Usage: ${job_id}"
    echo "=============================================="
    sacct -j ${job_id} --format=JobID,Elapsed,MaxRSS,MaxVMSize,AveRSS,State
}

# Clean old log files
pss_clean_logs() {
    local days=${1:-7}
    echo "Cleaning logs older than ${days} days..."
    find logs/slurm -name "*.out" -mtime +${days} -delete
    find logs/slurm -name "*.err" -mtime +${days} -delete
    echo "Done."
}

# Show summary of experiment results
pss_results() {
    echo "=============================================="
    echo "Experiment Results Summary"
    echo "=============================================="

    echo ""
    echo "=== Classification Results ==="
    for dataset in pg19 cnn_dailymail wikitext; do
        result_file="results/${dataset}/classification/classification_results.json"
        if [ -f "${result_file}" ]; then
            echo ""
            echo "${dataset}:"
            python -c "import json; d=json.load(open('${result_file}')); print(f'  AUC: {d.get(\"auc_mean\", 0):.3f} ± {d.get(\"auc_std\", 0):.3f}')"
        fi
    done

    echo ""
    echo "=== Cross-Domain Results ==="
    if [ -f "results/cross_domain/auc_matrix.csv" ]; then
        cat results/cross_domain/auc_matrix.csv
    fi
}

# Submit quick test job
pss_test() {
    echo "Submitting quick test job..."
    sbatch --export=DATASET=pg19,SKIP_GENERATION=1,SKIP_PARAPHRASING=1 \
        --time=00:30:00 \
        slurm/run_experiment.sh
}

# =============================================================================
# Help
# =============================================================================

pss_help() {
    echo "=============================================="
    echo "PSS Job Utilities"
    echo "=============================================="
    echo ""
    echo "Available commands:"
    echo "  pss_status          Show status of all PSS jobs"
    echo "  pss_job_info <id>   Show detailed job info"
    echo "  pss_logs <id>       View job logs"
    echo "  pss_follow <id>     Follow logs in real-time"
    echo "  pss_cancel <id>     Cancel a specific job"
    echo "  pss_cancel_all      Cancel all PSS jobs"
    echo "  pss_completed [n]   Show completed jobs (last n days)"
    echo "  pss_usage <id>      Show resource usage"
    echo "  pss_clean_logs [n]  Clean logs older than n days"
    echo "  pss_results         Show experiment results summary"
    echo "  pss_test            Submit quick test job"
    echo "  pss_help            Show this help message"
    echo ""
}

# =============================================================================
# Print Available Commands on Source
# =============================================================================

echo "PSS job utilities loaded. Type 'pss_help' for available commands."
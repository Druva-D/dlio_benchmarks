#!/bin/bash
#SBATCH --job-name=dlio_benchmark
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# These are overridden by run_benchmark_suite.py via sbatch CLI flags:
#   --job-name, --output, --error, --chdir, etc.

set -e
set -x

# ── Environment ──────────────────────────────────────────────────────────────
export DFTRACER_ENABLE=1
export DFTRACER_INC_METADATA=1
export DFTRACER_LOG_LEVEL=INFO
export DLIO_LOG_LEVEL=INFO

CONDA_ENV_PATH="${CONDA_ENV_PATH:-/home/dlio/dlio_shared/miniconda3/envs/dlio}"
TORCH_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/torch/lib"
DFTRACER_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/dftracer/lib"
NVIDIA_PKG_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/nvidia"
NVIDIA_LIB_PATHS=$(find "$NVIDIA_PKG_PATH" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="$DFTRACER_LIB_PATH:$TORCH_LIB_PATH:${NVIDIA_LIB_PATHS}$LD_LIBRARY_PATH"
export PATH="$CONDA_ENV_PATH/bin:$PATH"

# ── NCCL settings for multi-GPU ─────────────────────────────────────────────
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0

# ── Workload (set by run_benchmark_suite.py via --export) ────────────────────
WORKLOAD="${WORKLOAD:-resnet_pt}"
GENERATE_DATA="${GENERATE_DATA:-False}"
TRAIN="${TRAIN:-True}"
EPOCHS="${EPOCHS:-1}"

echo "=== DLIO Benchmark Job ==="
echo "  Job ID:    $SLURM_JOB_ID"
echo "  Nodes:     $SLURM_JOB_NUM_NODES"
echo "  Tasks:     $SLURM_NTASKS"
echo "  GPUs/node: $SLURM_GPUS_PER_NODE"
echo "  Workload:  $WORKLOAD"
echo "  CWD:       $(pwd)"

# ── Run ──────────────────────────────────────────────────────────────────────
srun --mpi=pmix \
    dlio_benchmark \
    --config-dir dlio_benchmark/configs \
    workload=$WORKLOAD \
    ++workload.workflow.generate_data=$GENERATE_DATA \
    ++workload.workflow.train=$TRAIN \
    ++workload.train.epochs=$EPOCHS

echo "=== Job $SLURM_JOB_ID complete ==="

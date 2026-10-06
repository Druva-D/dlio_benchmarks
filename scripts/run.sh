#!/bin/bash
# Run DLIO benchmark with mpirun (local) or srun (inside Slurm allocation).
# Expected to be invoked with cwd=dlio_benchmark repo root.
#
# Usage:
#   ./run.sh              # auto-detect: srun if inside Slurm, mpirun otherwise
#   ./run.sh --srun       # force srun
#   ./run.sh --mpirun     # force mpirun
set -e
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

# ── Parse mode ───────────────────────────────────────────────────────────────
MODE="auto"
for arg in "$@"; do
    case "$arg" in
        --srun)   MODE="srun" ;;
        --mpirun) MODE="mpirun" ;;
    esac
done

if [ "$MODE" = "auto" ]; then
    if [ -n "$SLURM_JOB_ID" ]; then
        MODE="srun"
    else
        MODE="mpirun"
    fi
fi

# ── Environment ──────────────────────────────────────────────────────────────
export DFTRACER_ENABLE=1
export DFTRACER_INC_METADATA=1
export DFTRACER_TRACE_COMPRESSION=1  # Set to 0 for plain .pfw output
export DFTRACER_LOG_LEVEL=INFO
export DLIO_LOG_LEVEL=DEBUG
MPI_PREFIX="${MPI_PREFIX:-$CONDA_BASE_PATH}"

export PATH="$CONDA_ENV_PATH/bin:$PATH"

# Drop fs cache (best-effort)
if sudo -n true 2>/dev/null; then
    sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
fi

# ── Workload defaults ────────────────────────────────────────────────────────
WORKLOAD="${WORKLOAD:-resnet_pt}"
GENERATE_DATA="${GENERATE_DATA:-False}"
TRAIN="${TRAIN:-True}"
EPOCHS="${EPOCHS:-1}"

DLIO_ARGS="--config-dir configs workload=$WORKLOAD"
DLIO_ARGS="$DLIO_ARGS ++workload.workflow.generate_data=$GENERATE_DATA"
DLIO_ARGS="$DLIO_ARGS ++workload.workflow.train=$TRAIN"
DLIO_ARGS="$DLIO_ARGS ++workload.train.epochs=$EPOCHS"

# ── Launch ───────────────────────────────────────────────────────────────────
echo "Mode: $MODE"

if [ "$MODE" = "srun" ]; then
    srun --mpi=pmix dlio_benchmark $DLIO_ARGS
else
    # mpirun — adjust --host and -np for your cluster
    NPROCS="${NPROCS:-1}"
    HOSTS="${HOSTS:-$(hostname):$NPROCS}"

    mpirun --prefix "$MPI_PREFIX" \
           -x PATH -x LD_LIBRARY_PATH \
           -x DFTRACER_ENABLE -x DFTRACER_INC_METADATA -x DFTRACER_LOG_LEVEL -x DFTRACER_TRACE_COMPRESSION \
           --host "$HOSTS" \
           dlio_benchmark $DLIO_ARGS > output.dlio
fi

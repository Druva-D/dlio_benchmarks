#!/bin/bash
# Generate training data for a DLIO workload.
# Usage: ./generate_data.sh [workload]
#   workload  Config name without .yaml (default: resnet_pt)
#
# Examples:
#   ./generate_data.sh resnet_pt
#   ./generate_data.sh unet3d_pt
set -e
set -x

WORKLOAD="${1:-resnet_pt}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"
DLIO_DIR="$DLIO_BENCHMARK_DIR"
MPI_PREFIX="${MPI_PREFIX:-$CONDA_BASE_PATH}"
NPROCS="${NPROCS:-1}"
HOSTS="${HOSTS:-$(hostname):$NPROCS}"
export PATH="$CONDA_ENV_PATH/bin:$PATH"
export DFTRACER_LOG_LEVEL=DEBUG
export DLIO_LOG_LEVEL=DEBUG

echo "Generating data for workload: $WORKLOAD"

# Sync local config into dlio_benchmark
cp "$SCRIPT_DIR/../configs/${WORKLOAD}.yaml" \
   "$DLIO_DIR/dlio_benchmark/configs/workload/${WORKLOAD}.yaml"

cd "$DLIO_DIR"
mpirun --prefix "$MPI_PREFIX" \
    -np "$NPROCS" \
    --host "$HOSTS" \
    -x PATH -x LD_LIBRARY_PATH \
    "$CONDA_ENV_PATH/bin/dlio_benchmark" \
    --config-dir dlio_benchmark/configs \
    workload=$WORKLOAD \
    ++workload.workflow.generate_data=True \
    ++workload.workflow.train=False

echo "Data generation complete for $WORKLOAD"

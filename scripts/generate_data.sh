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
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DLIO_DIR="$(dirname "$SCRIPT_DIR")/../dlio_benchmark"

CONDA_ENV_PATH="/home/dlio/dlio_shared/miniconda3/envs/dlio"
TORCH_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/torch/lib"
DFTRACER_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/dftracer/lib"
NVIDIA_PKG_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/nvidia"
NVIDIA_LIB_PATHS=$(find "$NVIDIA_PKG_PATH" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="$DFTRACER_LIB_PATH:$TORCH_LIB_PATH:${NVIDIA_LIB_PATHS}$LD_LIBRARY_PATH"

echo "Generating data for workload: $WORKLOAD"

# Sync local config into dlio_benchmark
cp "$SCRIPT_DIR/../configs/${WORKLOAD}.yaml" \
   "$DLIO_DIR/dlio_benchmark/configs/workload/${WORKLOAD}.yaml"

cd "$DLIO_DIR"
/home/dlio/dlio_shared/miniconda3/envs/dlio/bin/dlio_benchmark \
    --config-dir dlio_benchmark/configs \
    workload=$WORKLOAD \
    ++workload.workflow.generate_data=True \
    ++workload.workflow.train=False

echo "Data generation complete for $WORKLOAD"

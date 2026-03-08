#!/bin/bash
set -e
set -x

export DFTRACER_ENABLE=1
export DFTRACER_INC_METADATA=1
export DFTRACER_TRACE_COMPRESSION=0
export DFTRACER_LOG_LEVEL=INFO

CONDA_ENV_PATH=$(conda info --base)/envs/dlio
NVIDIA_PKG_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/nvidia"
TORCH_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/torch/lib"
DFTRACER_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/dftracer/lib"
NVIDIA_LIB_PATHS=$(find "$NVIDIA_PKG_PATH" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="$DFTRACER_LIB_PATH:$TORCH_LIB_PATH:${NVIDIA_LIB_PATHS}$LD_LIBRARY_PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Clean up old traces
rm -f resnet50_dftracer*.pfw resnet50_dftracer*.pfw.gz

$CONDA_ENV_PATH/bin/python "$SCRIPT_DIR/resnet50_dftracer.py"

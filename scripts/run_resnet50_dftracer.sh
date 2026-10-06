#!/bin/bash
set -e
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

export DFTRACER_ENABLE=1
export DFTRACER_INC_METADATA=1
export DFTRACER_TRACE_COMPRESSION=0
export DFTRACER_LOG_LEVEL=INFO

# Clean up old traces
rm -f resnet50_dftracer*.pfw resnet50_dftracer*.pfw.gz

$CONDA_ENV_PATH/bin/python "$SCRIPT_DIR/resnet50_dftracer.py"

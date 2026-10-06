#!/bin/bash
# Run DLIO benchmark (single process, local).
# Expected to be invoked with cwd=dlio_benchmark repo root.
set -e
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

export DFTRACER_ENABLE=1
export DFTRACER_INC_METADATA=1
# export DFTRACER_TRACE_COMPRESSION=0  # Set to 0 for plain .pfw output; default is 1 (.pfw.gz gzip compressed)
export DFTRACER_LOG_LEVEL=INFO
export DLIO_LOG_LEVEL=INFO

# Drop fs cache if possible, otherwise skip
# if sudo -n true 2>/dev/null; then
#     sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
# fi

# Run benchmark locally with 1 process for testing
# mpirun --prefix "$CONDA_BASE_PATH" \
#        -x PATH="$CONDA_ENV_PATH/bin:$PATH" \
#        --host anjuna3:2 \
#        taskset -c 1-20 
WORKLOAD="${WORKLOAD:-resnet_pt}"

"$CONDA_ENV_PATH/bin/dlio_benchmark" \
    --config-dir configs \
    workload=$WORKLOAD \
    ++workload.workflow.generate_data=False \
    ++workload.workflow.train=True \
    ++workload.train.epochs=1 \
    # ++workload.dataset.num_files_train=10000 \
    # ++workload.reader.data_loader=load_mem
    # ++workload.reader.batch_size=500

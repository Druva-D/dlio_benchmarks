#!/bin/bash
# Run DLIO benchmark (single process, local).
# Expected to be invoked with cwd=dlio_benchmark repo root.
set -e
set -x

export DFTRACER_ENABLE=1
export DFTRACER_INC_METADATA=1
# export DFTRACER_TRACE_COMPRESSION=0  # Set to 0 for plain .pfw output; default is 1 (.pfw.gz gzip compressed)
export DFTRACER_LOG_LEVEL=INFO
export DLIO_LOG_LEVEL=INFO

CONDA_ENV_PATH="/home/dlio/dlio_shared/miniconda3/envs/dlio"
TORCH_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/torch/lib"
DFTRACER_LIB_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/dftracer/lib"
NVIDIA_PKG_PATH="$CONDA_ENV_PATH/lib/python3.10/site-packages/nvidia"
NVIDIA_LIB_PATHS=$(find "$NVIDIA_PKG_PATH" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="$DFTRACER_LIB_PATH:$TORCH_LIB_PATH:${NVIDIA_LIB_PATHS}$LD_LIBRARY_PATH"

# Drop fs cache if possible, otherwise skip
# if sudo -n true 2>/dev/null; then
#     sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"
# fi

# Run benchmark locally with 1 process for testing
# mpirun --prefix /home/dlio/dlio_shared/miniconda3/ \
#        -x PATH=/home/dlio/dlio_shared/miniconda3/envs/dlio/bin:$PATH \
#        --host anjuna3:2 \
#        taskset -c 1-20 
WORKLOAD="${WORKLOAD:-resnet_pt}"

/home/dlio/dlio_shared/miniconda3/envs/dlio/bin/dlio_benchmark \
    --config-dir dlio_benchmark/configs \
    workload=$WORKLOAD \
    ++workload.workflow.generate_data=False \
    ++workload.workflow.train=True \
    ++workload.train.epochs=1 \
    # ++workload.dataset.num_files_train=10000 \
    # ++workload.reader.data_loader=load_mem
    # ++workload.reader.batch_size=500

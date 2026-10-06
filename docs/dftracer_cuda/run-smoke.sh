#!/usr/bin/env bash
set -euo pipefail
source /home/exouser/miniconda3/etc/profile.d/conda.sh
conda activate dlio
export RUN_ROOT="${RUN_ROOT:-/home/exouser/dlio_benchmark/hydra_log/pytorch_models_$(date +%Y%m%d_%H%M%S)}"
export DLIO_BENCHMARK_DIR="${DLIO_BENCHMARK_DIR:-/home/exouser/dlio_benchmark}"
expected_revision=$(git -C /home/exouser/dlio_benchmark rev-parse feat/pytorch-models)
actual_revision=$(git -C "$DLIO_BENCHMARK_DIR" rev-parse HEAD)
if [ "$actual_revision" != "$expected_revision" ]; then
  echo "DLIO source must match feat/pytorch-models ($expected_revision); found $actual_revision" >&2
  exit 1
fi
source /home/exouser/CoDL/scripts/common_env.sh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export PATH="$CONDA_ENV_PATH/bin:$PATH"
export PYTHONPATH="$DLIO_BENCHMARK_DIR${PYTHONPATH:+:$PYTHONPATH}"
export DFTRACER_ENABLE=1 DFTRACER_INC_METADATA=1
export DFTRACER_TRACE_COMPRESSION="${DFTRACER_TRACE_COMPRESSION:-1}"
export DFTRACER_LOG_LEVEL=INFO DLIO_LOG_LEVEL=INFO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN_ROOT/configs/workload"
cp /home/exouser/CoDL/docs/dftracer_cuda/launch_dlio.py "$RUN_ROOT/launch-dlio.py"
cp "$DLIO_BENCHMARK_DIR/dlio_benchmark/configs/config.yaml" "$RUN_ROOT/configs/config.yaml"
cp -r "$DLIO_BENCHMARK_DIR/dlio_benchmark/configs/hydra" "$RUN_ROOT/configs/"
cp /home/exouser/CoDL/configs/resnet_pt.yaml "$RUN_ROOT/configs/workload/resnet_pt.yaml"
# Use fresh worker processes with CUDA tracing unless the config specifies a method.
worker_context=$("$CONDA_ENV_PATH/bin/python" - "$RUN_ROOT/configs/workload/resnet_pt.yaml" <<'PYCONTEXT'
import sys
import yaml
with open(sys.argv[1]) as handle:
    reader = yaml.safe_load(handle).get("reader", {})
print(reader.get("multiprocessing_context", "spawn") if reader.get("read_threads", 0) > 0 else "")
PYCONTEXT
)
worker_args=()
if [ -n "$worker_context" ]; then
  worker_args+=("++workload.reader.multiprocessing_context=$worker_context")
fi
cd "$DLIO_BENCHMARK_DIR"
git log -1 --format="DLIO source: %H %D"
"$CONDA_ENV_PATH/bin/python" -c 'import dftracer.dftracer, dlio_benchmark, torch; print("DLIO:", dlio_benchmark.__file__); print("DFTracer:", dftracer.dftracer.__file__); print("CUDA:", torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available()'
"$CONDA_ENV_PATH/bin/python" "$RUN_ROOT/launch-dlio.py" \
  --config-path "$RUN_ROOT/configs" workload=resnet_pt \
  ++workload.workflow.generate_data=True \
  ++workload.workflow.train=True \
  ++workload.workflow.evaluation=False \
  ++workload.train.compute=True \
  ++workload.train.communication=False \
  ++workload.train.epochs=1 \
  ++workload.train.total_training_steps=4 \
  ++workload.dataset.num_files_train=8 \
  ++workload.dataset.num_files_eval=0 \
  ++workload.dataset.record_length_bytes=150528 \
  ++workload.dataset.data_folder="$RUN_ROOT/data" \
  ++workload.reader.batch_size=2 \
  ++workload.output.folder="$RUN_ROOT/run" \
  hydra.run.dir="$RUN_ROOT/run" "${worker_args[@]}" "$@" > "$RUN_ROOT/benchmark.log" 2>&1

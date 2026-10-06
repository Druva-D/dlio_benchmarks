# Local DFTracer installation and DLIO CUDA trace validation

Validation host: `/home/exouser`, 2026-09-30, conda environment `dlio`,
Python 3.11, PyTorch 2.14.0+cu130, NVIDIA GRID A100X-20C (20 GiB).
The commands below use the local DFTracer checkout, not a published binary wheel.

## Current validation: `feat/pytorch-models` with four readers

The requested DLIO branch is `feat/pytorch-models` (commit
`b3ac12d3d32fcfcdc371d586e5983a6d2f2f86a7`). The current test uses an
isolated worktree at
`/home/exouser/dlio_benchmark/hydra_log/pytorch_models_validation_20260930/source`
so the main checkout can remain on its own branch. The worktree has the
[reader trace cleanup patch](dftracer_cuda/pytorch-models-worker-trace-cleanup.patch)
applied as an uncommitted change. The patch applies to this branch's
`torch_data_loader.py`; it registers a multiprocessing finalizer in each reader
worker and explicitly shuts down PyTorch's persistent workers during DLIO's
loader finalization. Without it, the benchmark exits successfully but all four
reader-process `.pfw.gz` files are zero bytes. `read_threads=4` in CoDL's
`configs/resnet_pt.yaml` is honored, and the launcher selects `spawn` for those
workers so CUDA initialization in the parent remains safe.

To reproduce the corrected run in conda `dlio`:

```bash
source /home/exouser/miniconda3/etc/profile.d/conda.sh
conda activate dlio
export CODL_ROOT=/home/exouser/CoDL
export VALIDATION_ROOT=/home/exouser/dlio_benchmark/hydra_log/pytorch_models_validation_20260930
# On this host the branch is available from /home/exouser/dlio_bare.
git -C /home/exouser/dlio_benchmark fetch /home/exouser/dlio_bare \
  feat/pytorch-models:refs/heads/feat/pytorch-models
git -C /home/exouser/dlio_benchmark worktree add --detach \
  "$VALIDATION_ROOT/source" feat/pytorch-models
git -C "$VALIDATION_ROOT/source" apply \
  "$CODL_ROOT/docs/dftracer_cuda/pytorch-models-worker-trace-cleanup.patch"
export DLIO_BENCHMARK_DIR="$VALIDATION_ROOT/source"
export RUN_ROOT="$VALIDATION_ROOT/four-readers-gzip-final"
mkdir -p "$RUN_ROOT"
bash "$CODL_ROOT/docs/dftracer_cuda/run-smoke.sh" \
  > "$RUN_ROOT/preflight.log" 2>&1
"$CONDA_PREFIX/bin/python" "$CODL_ROOT/docs/dftracer_cuda/summarize_traces.py" "$RUN_ROOT/run" \
  --require-reader-traces 4 > "$RUN_ROOT/trace-summary.json"
find "$RUN_ROOT/run" -name '*.pfw.gz' -size +0c -print0 | xargs -0 -r gzip -t
```

For an already-created worktree, skip `worktree add`; apply the patch only once.
Use `$CONDA_PREFIX/bin/python` for checks and tests: on this host an active
repository `.venv` can otherwise take precedence over conda on `PATH`.
`run-smoke.sh` checks the worktree's HEAD against `feat/pytorch-models`, copies
Hydra configs into RUN_ROOT, and puts data, logs, metrics and traces under
`hydra_log`. Compression defaults to `DFTRACER_TRACE_COMPRESSION=1`; set it to
`0` for plain `.pfw` output. The run used one rank, ResNet-50, eight generated
JPEG files, batch size two, four training steps, and four reader workers.
Hydra's resolved config is `run/.hydra/config.yaml`.

On this host, the corrected run exited 0. Its main compressed trace contains
81,246 events, including 76,970 CUDA events: 49,725 runtime API calls, 20,213
driver API calls, 3,310 kernels, 1,545 memory copies, 1,576 memory records,
332 sync operations, 156 memsets, and 113 overhead records. Each of the four
reader traces has 22 records, including `reader`, `data_loader`, and `data`
events. All five nonempty gzip traces pass `gzip -t`. An additional zero-byte
`-fork.pfw.gz` artifact has no events and is not a gzip stream; skip empty files
when testing gzip integrity. The [trace summary in the run directory]
(../../dlio_benchmark/hydra_log/pytorch_models_validation_20260930/four-readers-gzip-final/trace-summary.json)
contains complete counts and filenames. Kernel duration remains zero on this
host, so the trace demonstrates CUDA activity but cannot support GPU timing
analysis. The optional `--require-gpu-timing` check exits 2 on this run.

The final run directory also contains `benchmark.log` (training progress and
metrics), `preflight.log` (resolved DLIO/DFTracer paths and CUDA availability),
`run/dlio.log`, an empty `run/dft.log`, `run/.hydra/` (resolved configuration and
overrides), and `run/0_output.json`, `run/0_per_epoch_stats.json`, and
`run/summary.json` (DLIO metrics). The PFW files contain the application and
reader events described above; the zero-byte fork artifact contains none.

For uncompressed output on the same pinned source, the following second run
completed successfully and produced one 20,332,459-byte application `.pfw`
with 81,289 events, including 76,970 CUDA events and 3,310 kernels:

```bash
export RUN_ROOT="$VALIDATION_ROOT/zero-readers-plain"
export DFTRACER_TRACE_COMPRESSION=0
mkdir -p "$RUN_ROOT"
bash "$CODL_ROOT/docs/dftracer_cuda/run-smoke.sh" \
  ++workload.reader.read_threads=0 > "$RUN_ROOT/preflight.log" 2>&1
"$CONDA_PREFIX/bin/python" "$CODL_ROOT/docs/dftracer_cuda/summarize_traces.py" \
  "$RUN_ROOT/run" --require-reader-traces 0 > "$RUN_ROOT/trace-summary.json"
```

The validator's `--require-reader-traces 4` check passes on the corrected run
and fails on the clean branch with `Expected 4 nonempty reader traces; found 0`.
It also accepts the plain run with `--require-reader-traces 0`. Relevant
`feat/pytorch-models` model, framework, benchmark, communication, and loader
tests were run in conda `dlio` with this command: 

```bash
cd "$DLIO_BENCHMARK_DIR"
export PYTHONPATH="$DLIO_BENCHMARK_DIR${PYTHONPATH:+:$PYTHONPATH}"
DFTRACER_ENABLE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$CONDA_PREFIX/bin/python" -m pytest --import-mode=importlib -q \
  tests/pytorch_models_test.py tests/pytorch_framework_test.py \
  tests/native_framework_batch_test.py tests/pytorch_benchmark_test.py \
  tests/config_communication_test.py tests/synthetic_data_loader_test.py \
  > "$VALIDATION_ROOT/pytest-pytorch-models-conda.log" 2>&1
```

Result: **17 passed, 2 skipped**. The full log is
`$VALIDATION_ROOT/pytest-pytorch-models-conda.log`.

The first run on the clean branch is preserved as
`$VALIDATION_ROOT/four-readers-gzip`: it completed and captured CUDA in the
main process, while its reader files were empty. The corrected run is
`four-readers-gzip-final`. Preliminary runs made while the shared checkout was
changing branches are labeled `preliminary-*` and are not used as branch
validation. An earlier patched confirmation run is retained in
`$VALIDATION_ROOT/four-readers-gzip-fixed`. The source patch is needed to
retain per-reader traces; the unmodified branch is still useful when only the
parent CUDA trace is required.

## Historical validation on `feat/compute_modelling`

The following build details and earlier trace analysis were recorded before the
requested branch changed. Their `artifacts/` paths describe those earlier runs;
all current validation outputs and the smoke script default are under
`hydra_log/`.

## Prerequisites and source selection

```bash
source /home/exouser/miniconda3/etc/profile.d/conda.sh
conda activate dlio
export CODL_ROOT=/home/exouser/CoDL
export DFTRACER_SRC=/home/exouser/dftracer
export RUN_ROOT=/home/exouser/dlio_benchmark/artifacts/dftracer_cuda_20260930
mkdir -p "$RUN_ROOT"
```

DFTracer base revision: `e4034fb`, with the CUDA 13.0 compatibility fix below.
The primary DLIO checkout is on branch `test` (`739190f`), whose PyTorch compute
implementation sleeps instead of running a GPU model. Setting `train.compute=True`
in that checkout does not add real CUDA kernels. Use the branch specified by
CoDL's `setup.sh`, `feat/compute_modelling`. This validation preserves the primary
checkout and uses an isolated worktree at revision
`a84fa4a67d060de917e9dec011b4e7b395483fb7`:

```bash
# Run once; reuse this directory if it already exists.
git -C /home/exouser/dlio_benchmark worktree add --detach \
  "$RUN_ROOT/dlio-compute" a84fa4a67d060de917e9dec011b4e7b395483fb7
export DLIO_BENCHMARK_DIR="$RUN_ROOT/dlio-compute"
# Select this source for this process and its children; retain the existing
# editable DLIO installation and the main checkout's branch.
export PYTHONPATH="$DLIO_BENCHMARK_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

## CUDA 13.0 source compatibility fix

This DFTracer revision selects `CUpti_ActivityKernel11` for all CUDA 13.x builds,
but the installed CUDA 13.0.85 CUPTI header provides `CUpti_ActivityKernel10`.
In `src/dftracer/core/function/cuda/intercept.cpp`, the start of the CUDA 13.x
selection must read:

```cpp
#if DFTRACER_CUDA_VERSION >= DFTRACER_GET_VERSION(13, 0, 0)
#if DFTRACER_CUDA_VERSION >= DFTRACER_GET_VERSION(13, 1, 0)
#define DFT_CUPTI_KERNEL_T CUpti_ActivityKernel11
#else
// CUDA 13.0 ships Kernel10; Kernel11 first appears in CUDA 13.1.
#define DFT_CUPTI_KERNEL_T CUpti_ActivityKernel10
#endif
```

Leave the other CUDA 13.x record selections unchanged. The local DFTracer checkout
already has this fix; `dftracer-cuda13.patch` alongside this guide records it for
review and future automation. Do not apply it a second time. Only CUDA 13.0 was
built and exercised in this validation.

## Build and install in `dlio`

PyTorch's installed CUDA runtime/CUPTI packages provide headers and libraries under
`site-packages/nvidia/cu13`; a system CUDA toolkit or `nvcc` is unnecessary for
this DFTracer build. The additional matching CRT package supplies the missing
`crt/host_defines.h` development header.

```bash
"$CONDA_PREFIX/bin/python" -m pip install nvidia-cuda-crt==13.0.88
export DFTRACER_ENABLE_CUDA_TRACING=ON DFTRACER_WHEEL=1
export DFTRACER_CUDA_PATH="$("$CONDA_PREFIX/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13"
export DFTRACER_CMAKE_ARGS="-DCUPTI_LIBRARY=$DFTRACER_CUDA_PATH/lib/libcupti.so.13 -DPython_EXECUTABLE=$CONDA_PREFIX/bin/python -DPython_ROOT_DIR=$CONDA_PREFIX -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python"
export JOBS=4
set -o pipefail
"$CONDA_PREFIX/bin/python" -m pip wheel --verbose --no-cache-dir --no-deps "$DFTRACER_SRC" \
  --wheel-dir "$RUN_ROOT/wheels" 2>&1 | tee "$RUN_ROOT/build-wheel.log"
"$CONDA_PREFIX/bin/python" -m pip install --force-reinstall --no-deps "$RUN_ROOT"/wheels/dftracer-*.whl
"$CONDA_PREFIX/bin/python" -m pip install "dftracer-utils>=0.0.10"
"$CONDA_PREFIX/bin/python" -m pip install --force-reinstall --no-deps pydftracer==2.0.4
"$CONDA_PREFIX/bin/python" -m pip check
# This build reused yaml-cpp 0.6.3 from an earlier DFTracer dependency build;
# the wheel omitted this external library. Install that exact dependency.
cmake --install "$DFTRACER_SRC/build/temp.linux-x86_64-cpython-311/dftracer.dftracer/src/yaml-cpp-build" \
  --prefix "$CONDA_PREFIX"
```

Activate `dlio` before building and pin the CMake Python interpreter: the initial
attempt from conda `base` mixed Python 3.14 discovery with the Python 3.11 target.
Pin `CUPTI_LIBRARY` because this pip package provides `libcupti.so.13` without the
unversioned `libcupti.so` that CMake's finder normally searches for.

`DFTRACER_WHEEL=1` is essential for this checkout: the default source build
stages native libraries directly into the installed package, then pip can delete
them while uninstalling the previous version. Wheel mode packages those files.
The previous uninstall also removed the shared `dftracer/python` namespace even
though pip still reported `pydftracer` installed; reinstall that wrapper after
installing the native wheel. An import check is required, not just `pip show`.

The yaml-cpp step above is specific to the observed cached dependency build:
`libdftracer_core.so.4.2.1` required `libyaml-cpp.so.0.6`, while conda base only
had ABI 0.9. The matching 0.6.3 library is installed into `dlio/lib`, with headers
and CMake metadata, using its existing CMake install manifest. This is a local
CMake installation, not a conda-managed package. The run adds `$CONDA_PREFIX/lib`
to `LD_LIBRARY_PATH`. For a fresh build, resolve the library selected by CMake
rather than assuming this cached build directory exists or symlinking ABI 0.9
to ABI 0.6. Future automation should stage all native dependencies into the wheel
or explicitly provision a matching yaml-cpp runtime in the environment.

This is a CUDA-enabled build with the default MPI, HDF5, PAPI, HIP and Variorum
tracing options disabled. DLIO can still use MPI through mpi4py; DFTracer's MPI
interception is a separate build feature. Do not replace this installation with
a portable prebuilt DFTracer wheel and expect CUDA tracing to remain enabled.

## Short DLIO run using CoDL configuration

The saved, executed launcher is `$RUN_ROOT/run-smoke.sh`. It sources CoDL's
`scripts/common_env.sh`, copies CoDL's `configs/resnet_pt.yaml` to an isolated
Hydra config directory, then supplies small-run overrides. It executes one MPI
rank directly, generates eight JPEG files, and trains ResNet-50 for one epoch,
four steps, batch size two. `read_threads=0` keeps file I/O and GPU compute in the
same process; distributed communication and evaluation are disabled.

The direct `dlio_benchmark` entry point constructs its CUDA model before
initializing DFTracer. On this host, that caused
`cuptiActivityRegisterCallbacks failed: status 15` (`CUPTI_ERROR_NOT_INITIALIZED`),
while the benchmark itself still exited successfully and generated Python-only
traces. Early/late initialization probes reproduced the difference. Use the
[single-rank launcher](dftracer_cuda/launch_dlio.py) to initialize DFTracer before
importing/constructing DLIO's model, disable DLIO's duplicate initialization and
finalization, and finalize the trace in `finally`.

```bash
cp "$CODL_ROOT/docs/dftracer_cuda/launch_dlio.py" "$RUN_ROOT/launch-dlio.py"
# RUN_ROOT must already contain the compute worktree created above.
bash "$CODL_ROOT/docs/dftracer_cuda/run-smoke.sh" \
  > "$RUN_ROOT/preflight.log" 2>&1
```

The [complete smoke-run shell script](dftracer_cuda/run-smoke.sh) records every
environment variable and Hydra override. Compression now defaults to `1`
(`.pfw.gz`), with `DFTRACER_TRACE_COMPRESSION=0` available for plain traces.
Use a fresh RUN_ROOT for a new run to preserve previous outputs. This older
run used the compute worktree. The current script requires a
`feat/pytorch-models` worktree via `DLIO_BENCHMARK_DIR`, defaults to a
`hydra_log` RUN_ROOT, and copies config files, data, and output there. It does not alter CoDL's workload config.
The successful command uses `$CONDA_PREFIX/lib` in addition to the paths from
CoDL's `common_env.sh` so the installed yaml-cpp library can be found.

## Validate the trace contents

```bash
"$CONDA_PREFIX/bin/python" "$CODL_ROOT/docs/dftracer_cuda/summarize_traces.py" "$RUN_ROOT/run" \
  > "$RUN_ROOT/trace-summary.json"
# Optional stricter check: exits 2 on this host because GPU durations are zero.
"$CONDA_PREFIX/bin/python" "$CODL_ROOT/docs/dftracer_cuda/summarize_traces.py" "$RUN_ROOT/run" \
  --require-gpu-timing
```

The verifier parses every JSONL record, requires finalized metadata reporting
`build.cuda=1`, checks CUDA type ID 14 and nonnegative times, and requires actual
runtime API, kernel and memcpy events. It handles `.pfw` and `.pfw.gz`. This
checkout's schema uses integer `type`/`ph` fields, not Chrome's string phases;
use the actual schema rather than older example parsers. Empty child traces
are listed separately and do not count as CUDA capture success.

## Compression enabled: rerun results

The CoDL smoke launcher now sets:

```bash
export DFTRACER_TRACE_COMPRESSION="${DFTRACER_TRACE_COMPRESSION:-1}"
```

The compressed rerun reused the same compute worktree and preserved the original
uncompressed results. Exact invocation (the output directory was new):

```bash
export RUN_ROOT=/home/exouser/dlio_benchmark/artifacts/dftracer_cuda_gzip_20260930
export DLIO_BENCHMARK_DIR=/home/exouser/dlio_benchmark/artifacts/dftracer_cuda_20260930/dlio-compute
mkdir -p "$RUN_ROOT"
cp /home/exouser/CoDL/docs/dftracer_cuda/launch_dlio.py "$RUN_ROOT/launch-dlio.py"
DFTRACER_TRACE_COMPRESSION=1 bash /home/exouser/CoDL/docs/dftracer_cuda/run-smoke.sh \
  > "$RUN_ROOT/preflight.log" 2>&1
```

Use a new output directory for subsequent runs. The benchmark exited 0 and
completed all four steps. The main trace is:

`/home/exouser/dlio_benchmark/artifacts/dftracer_cuda_gzip_20260930/run/trace-0-of-1-cc9d7ecf9ee332b4-app.pfw.gz`

- Gzip magic bytes, `gzip -t`, and complete decompression: **PASS**.
- Compressed size: **1,071,155 bytes**; decompressed size: **20,333,600 bytes**
  (**94.73% smaller**).
- All JSONL records parsed: **81,296** records, including **76,970 CUDA** records
  and **3,310 kernels**. Every category count matches the uncompressed run below.
- Final metadata: `cfg.compression=1`, `build.cuda=1`; four compute regions.
- Upstream `test/py/cuda_test.py` rerun with `DFTRACER_TRACE_COMPRESSION=1`:
  **PASS**; its compressed trace also passes `gzip -t` and contains CUDA kernels
  and runtime API events.
- Strict GPU timing check: **FAIL**, exit code **2**. All kernel durations remain
  zero; compression does not resolve the earlier timing limitation.

`trace-0-of-1-3dbf8de8bbb4ae93-fork.pfw.gz` is an empty child-process artifact,
not a valid gzip stream. It contains no events and is excluded from gzip
integrity success. Downstream scripts should explicitly report/skip zero-byte
child artifacts before invoking `gzip -t` or requiring records.

The [compressed-run event summary](dftracer_cuda/validated-gzip-summary.json) and
[gzip integrity report](dftracer_cuda/gzip-integrity.json) preserve the results.
The fresh output directory also contains `benchmark.log`, `preflight.log`,
`cuda-unit.log`, the CUDA unit-test trace, `trace-summary.json`, and the strict
GPU timing report/exit code. This rerun did not rebuild DFTracer.

## Original uncompressed result

The final run exited 0 and completed all four ResNet training steps. There were
81,296 records, of which 76,970 were CUDA records. The main trace is
`/home/exouser/dlio_benchmark/artifacts/dftracer_cuda_20260930/run/trace-0-of-1-a7dea690ce7eb5b6-app.pfw`
(20,333,290 bytes). An additional `trace-0-of-1-7de95aaf43cfcaa5-fork.pfw` is empty.
The [machine-readable summary](dftracer_cuda/validated-summary.json) includes
per-file counts, all categories, sample event names, timing checks, and final
DFTracer build metadata. Raw traces and build logs remain under RUN_ROOT.

| Category | Records | Contents |
| --- | ---: | --- |
| `CUDA_DRIVER_API` | 20,213 | CUDA driver API calls |
| `CUDA_KERNEL` | 3,310 | GPU kernel names, grid/block dimensions, registers, and correlation IDs |
| `CUDA_MEMCPY` | 1,545 | Copies and their direction, bytes, devices, streams, and correlation IDs |
| `CUDA_MEMORY` | 1,576 | Allocation/free records and byte counts |
| `CUDA_MEMSET` | 156 | Device memory set operations |
| `CUDA_OVERHEAD` | 113 | CUPTI instrumentation overhead |
| `CUDA_RUNTIME_API` | 49,725 | CUDA runtime calls, including kernel launch and memory APIs |
| `CUDA_SYNC` | 332 | Stream/context synchronization |
| `TorchFramework` | 8 | Forward/backward application regions |
| `ai_framework` | 12 | Framework initialization and loader operations |
| `ai_root` | 1 | Top-level AI workload region |
| `compute` | 4 | Four training compute regions |
| `config` | 11 | Configuration and dataset discovery operations |
| `data` | 16 | Sample read/preprocess regions |
| `data_loader` | 7 | DLIO loader lifecycle |
| `dataloader` | 8 | Iterator/batch fetch instrumentation |
| `dftracer` | 8 | Start/end, host/thread metadata, hashes, configuration, and build flags |
| `dlio_benchmark` | 3 | Benchmark lifecycle |
| `dynamo` | 4,164 | PyTorch graph/operator instrumentation, including forward/backward |
| `generator` | 17 | JPEG dataset generation |
| `pipeline` | 2 | Epoch/block regions |
| `reader` | 33 | Dataset reader operations |
| `storage` | 32 | Storage operations |

Other generated logs/artifacts:

- `benchmark.log`: combined DLIO stdout/stderr, four-step completion, and metrics.
- `preflight.log`: resolved Python module paths and PyTorch CUDA availability.
- `run/dlio.log`: DLIO application log.
- `run/dft.log`: Python DFTracer diagnostic log; empty for this successful run.
- `run/0_output.json`, `run/0_per_epoch_stats.json`, `run/summary.json`: DLIO metrics.
- `run/.hydra/`: resolved Hydra configuration and overrides.
- `build-wheel.log`, `install-wheel.log`, `install-yaml.log`: final build/install evidence.
- `pip-before.txt`, `pip-after.txt`: environment package snapshots.
- `benchmark-no-cuda.log`, `run-no-cuda/`: preserved direct-launch failure evidence.
- `cuda-unit/`, `cuda-unit.log`: passing upstream CUDA-event presence test.
- `probe-early*`, `probe-late*`: initialization-order diagnostic probes.
- `torch-profiler-check*`, `torch-profiler-early*`: independent profiler diagnostics.

There are no `POSIX` or `STDIO` syscall records in the final trace; Python
reader/storage/data regions are present. Also absent: CUDA peer-to-peer copies,
graphs, NVTX markers and unified-memory categories; MPI, HDF5, HIP, PAPI,
Variorum and system telemetry events. Absence here does not mean every category
is unsupported: this single-GPU workload does not exercise all CUDA features,
and optional non-CUDA backends were not enabled. No service telemetry process
was launched.

## Timing limitation: capture passes, GPU timing fails

All 3,310 kernel records have `ts=0` and `dur=0`; all 156 memset records also have
zero timestamps and durations. All 1,545 memcpy durations are zero, with 324
zero timestamps. Runtime/driver calls and synchronization have timestamps on
the application timeline; many short API calls round to zero microseconds.
Allocation/free records are instantaneous by design. Do not derive GPU compute
time, utilization, or overlap from this trace's kernel/copy durations.

NVIDIA documents zero start/end timestamps as unavailable kernel timing in the
[CUDA 13.0 CUPTI Kernel10 schema](https://docs.nvidia.com/cupti/13.0.1/api/structCUpti__ActivityKernel10.html).
The standalone DFTracer CUDA test reproduced invalid GPU timing while capturing
names and API records. A separate PyTorch profiler also failed late CUPTI
initialization; starting it early avoided that error but exported no kernel
records. These observations suggest a driver/CUPTI/vGPU timing issue, but do not
prove its root cause. No driver permissions, vGPU configuration, or system
profiling restrictions were changed. The GPU timing check intentionally remains
failed rather than replacing missing device timestamps with host timings.

This was a tracing smoke test on eight samples, with warmup/compilation overhead.
The DLIO throughput/utilization summary is not a performance conclusion.

## Changes needed when automating in CoDL

1. Activate the requested conda environment and use its Python for every install
   and launch; check the native import and `pip check` after installation.
2. Build local DFTracer with CUDA/CUPTI enabled, the CUDA 13.0 source fix, explicit
   versioned CUPTI library and interpreter selection, and wheel packaging.
   Provision yaml-cpp and reinstall the shared Python wrapper as described above.
3. Select a DLIO revision that executes a GPU model, and verify its import path.
   `train.compute=True` on the current `test` branch is insufficient.
4. Initialize DFTracer before creating the CUDA model/context; the supplied
   launcher is intentionally single-rank. A distributed version needs rank-aware
   output paths and initialization before model construction in each rank.
5. Keep tracing flags and runtime library paths consistent on every rank.
   `DFTRACER_TRACE_COMPRESSION=0` generates plain `.pfw`; `1` produces `.pfw.gz`.
   CUDA tracing is a build feature, not a runtime flag that enables a portable wheel.
6. Discover both `*.pfw` and `*.pfw.gz`, including hostname/hash and `-app`/`-fork`
   suffixes. Existing CoDL scripts that assume a literal `trace-0-of-1.pfw` or
   `resnet50_pure.pfw` will miss this revision's output.
7. Check process exit status, completed training steps, finalized metadata and
   real CUDA category counts. A successful process exit and `build.cuda=1` alone
   did not detect the initial CUPTI failure. Make GPU timing a separate, explicit
   requirement when the downstream analysis needs it.
8. Review `scripts/run.sh` before reusing it: it currently uses `--config-dir configs`
   although DLIO's config tree is under `dlio_benchmark/configs`; it defaults MPI
   prefix to conda base although this host's MPI executable is `/usr/bin/mpirun`;
   and it writes a fixed `output.dlio`. The smoke run uses a direct single-rank
   launch with explicit isolated config/output paths. Multi-rank launch
   remains unvalidated; the current section above validates four reader workers.

Existing CoDL edits and main DLIO branch were preserved. The only DFTracer source
change is the included CUDA 13.0 record-type patch. No changes were committed.

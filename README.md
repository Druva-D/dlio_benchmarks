# DLIO Benchmark Suite


Runs DLIO benchmarks with multiple data loaders (pytorch, load_mem, synthetic), renames output directories, and runs the analysis pipeline.

## Setup

```bash
bash setup.sh --clone-dlio
```

## Available Workloads

| Config | Model | Description |
|--------|-------|-------------|
| `resnet_pt` | ResNet-50 | CNN image classification (JPEG) |
| `resnet_h100` | ResNet-50 | H100-optimized ResNet config |
| `unet3d_pt` | UNet3D | 3D medical image segmentation (NPZ) |

Configs are in `configs/`. Each sets compute, communication, data loader, dataset size, and batch size.

## Generate Data

Before running a workload for the first time, generate its training data:

```bash
./scripts/generate_data.sh resnet_pt
./scripts/generate_data.sh unet3d_pt
```

## Run Benchmarks

```bash
# Run with default config (resnet_pt)
python run_benchmark_suite.py my_run

# Run with unet3d
python run_benchmark_suite.py my_run --config unet3d_pt

# Disable compute and communication
python run_benchmark_suite.py my_run --config unet3d_pt --nocompute

# Run via Slurm
python run_benchmark_suite.py my_run --config unet3d_pt --slurm --partition=gpu --nodes=2 --gpus-per-node=4
```

The suite runs each data loader (pytorch, load_mem, synthetic) in sequence, renames output directories, and runs analysis.

## Options

| Flag | Description |
|------|-------------|
| `--config CONFIG` | Workload config name without `.yaml` (default: `resnet_pt`) |
| `--nocompute` | Disable compute and communication |
| `--dataloader-only` | Run only the pytorch data loader with nocompute (single run, no analysis) |
| `--slurm` | Submit jobs via sbatch |
| `--partition` | Slurm partition |
| `--nodes` | Number of nodes |
| `--gpus-per-node` | GPUs per node |
| `--time-limit` | Slurm time limit |

## Calibrating Sleep Time

For synthetic and load_mem loaders, calibrate the per-batch sleep time after running a pytorch baseline:

```bash
python scripts/calibrate_sleep.py <pytorch_run_dir>
```

Update `DLIO_SLEEP_TIME` in `run_benchmark_suite.py` with the result.

## Experiments

### Motivation: Pure Training vs DLIO Dataloader-Only

Compares native PyTorch training (real disk I/O + compute) against DLIO running only the data loader (no compute). This motivates DLIOScope by showing the I/O overhead that DLIO simulates vs real training.

**Script:** `scripts/run_resnet50_pure.sh`

Runs 3 steps automatically:
1. `resnet50_pure.py` — native PyTorch ResNet50 training loading real JPEG data from disk
2. `run_benchmark_suite.py --dataloader-only` — DLIO with pytorch loader, no compute
3. `pure_comparison_plot.py` — comparison plots from both `.pfw` traces

```bash
# Full pipeline (default: 20 steps, resnet_h100 config)
bash scripts/run_resnet50_pure.sh

# Customize
bash scripts/run_resnet50_pure.sh --num-steps 50 --batch-size 100 --config resnet_h100
```

Output plots in `results/resnet50_pure_vs_dlio/`:
- `compute_per_step.png` — per-step compute time bar chart
- `compute_comparison.png` — summary bars + box plot distribution
- `data_loading_breakdown.png` — stacked bar showing I/O vs compute per step

### Evaluation (Sec 4.2): Fidelity Validation

Verifies that DLIO faithfully reproduces the behavior of native PyTorch training. Compares forward pass, backward pass, and total compute time distributions between native training and DLIO (with `compute=True` and the pytorch data loader). Uses a two-sample KS test (p > 0.05) to assess distribution similarity.

**Script:** `scripts/run_fidelity.sh`

Runs 3 steps automatically:
1. `resnet50_pure.py` — native PyTorch training with real data
2. DLIO with `compute=True`, `communication=True`, pytorch data loader
3. `fidelity_plot.py` — distribution comparison with KS tests

```bash
# Full pipeline
bash scripts/run_fidelity.sh

# Customize
bash scripts/run_fidelity.sh --num-steps 50 --config resnet_h100
```

Output plots in `results/fidelity/`:
- `fidelity_boxplots.png` — side-by-side box plots for forward, backward, compute (with KS p-values)
- `fidelity_relative_diff.png` — horizontal bar chart of % difference per event
- `forward_pass_per_step.png`, `backward_pass_per_step.png`, `compute_per_step.png` — per-step overlays

## Output

Results are written to `dlio_benchmark/hydra_log/<model_name>/` and renamed as:
```
<run_name>_r<N>_<comp|nocomp>_<data|loadmem|synth>
```

Analysis plots are generated in `analysis/plots/<run_name>/`.


## Debugging

### `DFTracer was enabled but not available`

This message means `DFTRACER_ENABLE=1` was detected, but Python could not import
the native `dftracer.dftracer` extension. A common cause is having only the
`pydftracer` Python wrapper installed. It can also happen when DFTracer was built
for a different Python minor version, or when a launch script points to a
hard-coded `pythonX.Y/site-packages` directory.

Check the `dlio` environment with its own Python executable:

```bash
DLIO_PYTHON="$(conda info --base)/envs/dlio/bin/python"

"$DLIO_PYTHON" -c 'import sys; print(sys.version)'
"$DLIO_PYTHON" -m pip show dftracer pydftracer
DFTRACER_ENABLE=1 "$DLIO_PYTHON" -c \
  'import dftracer.dftracer; print("DFTracer native extension is available")'
```

If the last command fails with `ModuleNotFoundError`, install or rebuild the
native DFTracer package with the same interpreter:

```bash
"$DLIO_PYTHON" -m pip install --upgrade --force-reinstall --no-cache-dir dftracer
```

Run the import check again before launching the workload. The launcher should
also derive the site-packages directory from the environment's Python version,
as `scripts/run_resnet50_dftracer.sh` does, instead of hard-coding `python3.10`
or another version. Updating `LD_LIBRARY_PATH` alone cannot fix a missing native
extension. If pip cannot build DFTracer on the system, follow the
[DFTracer build instructions](https://dftracer.readthedocs.io/en/latest/build.html).


## Local DFTracer CUDA validation

See [the installation and DLIO trace guide](docs/dftracer-cuda.md) for the
validated `dlio` conda setup, CUDA 13.0 compatibility patch, reproducible smoke
run, complete event summary, and GPU timing limitations.

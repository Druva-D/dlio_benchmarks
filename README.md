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

## Pure Training Benchmarks

Standalone PyTorch training scripts instrumented with dftracer. No DLIO dependencies.
Use these to measure raw compute time and compare against DLIO runs.

### Run pure training

```bash
# UNet3D (default: batch_size=2, 128^3 volumes, 20 steps)
bash scripts/run_unet3d_pure.sh
bash scripts/run_unet3d_pure.sh --num-steps 50 --batch-size 4 --vol-size 64

# ResNet50 (default: batch_size=50, 387x387 images, 20 steps)
bash scripts/run_resnet50_pure.sh
bash scripts/run_resnet50_pure.sh --num-steps 50 --batch-size 100 --img-size 224
```

Each produces a `.pfw` dftracer trace with `compute`, `forward_pass`, and `backward_pass` events per step.

### Compare pure training vs DLIO

Use `pure_comparison_plot.py` to parse `.pfw` traces and generate comparison plots:

```bash
# 1. Run DLIO without compute (pure I/O)
python run_benchmark_suite.py my_run --config unet3d_pt --nocompute

# 2. Run pure training
bash scripts/run_unet3d_pure.sh

# 3. Plot comparison
python scripts/pure_comparison_plot.py \
    --pure   unet3d_pure*.pfw \
    --dlio   dlio_benchmark/hydra_log/unet3d/<run_dir>/trace-0-of-1.pfw \
    --output results/unet3d_comparison

# Multiple DLIO traces (e.g. data loader vs synthetic)
python scripts/pure_comparison_plot.py \
    --pure   resnet50_pure*.pfw \
    --dlio   hydra_log/resnet50/<data_run>/trace-0-of-1.pfw \
             hydra_log/resnet50/<synth_run>/trace-0-of-1.pfw \
    --dlio-labels "DLIO (data)" "DLIO (synthetic)" \
    --output results/resnet50_comparison
```

Output plots:
- `compute_per_step.png` — per-step compute time bar chart
- `compute_comparison.png` — summary bars + box plot distribution
- `forward_pass_per_step.png`, `backward_pass_per_step.png` — same for fwd/bwd
- `overview.png` — all events side-by-side box plots

## Output

Results are written to `dlio_benchmark/hydra_log/<model_name>/` and renamed as:
```
<run_name>_r<N>_<comp|nocomp>_<data|loadmem|synth>
```

Analysis plots are generated in `analysis/plots/<run_name>/`.

#!/bin/bash
# Full comparison pipeline: pure PyTorch UNet3D training vs DLIO dataloader-only.
#
# 1. Runs unet3d_pure.py (native PyTorch training, synthetic data)
# 2. Runs DLIO benchmark with --dataloader-only (pytorch loader, nocompute)
# 3. Plots the comparison using pure_comparison_plot.py
#
# Usage:
#   bash scripts/run_unet3d_pure.sh [--num-steps N] [--config CONFIG]
#   bash scripts/run_unet3d_pure.sh --num-steps 50 --config unet3d_pt
set -e

# ── Parse arguments ──────────────────────────────────────────────────────────
NUM_STEPS=20
CONFIG="unet3d_pt"
BATCH_SIZE=2
OUTPUT_DIR="results/unet3d_pure_vs_dlio"

while [[ $# -gt 0 ]]; do
    case $1 in
        --num-steps)   NUM_STEPS="$2";   shift 2 ;;
        --config)      CONFIG="$2";      shift 2 ;;
        --batch-size)  BATCH_SIZE="$2";  shift 2 ;;
        --output-dir)  OUTPUT_DIR="$2";  shift 2 ;;
        *)             echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Environment setup ────────────────────────────────────────────────────────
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
BENCH_DIR="$(dirname "$SCRIPT_DIR")"
DLIO_DIR="$(dirname "$BENCH_DIR")/dlio_benchmark"
PYTHON="$CONDA_ENV_PATH/bin/python"

RUN_NAME="unet3d_pure_$(date +%Y%m%d_%H%M%S)"

echo "============================================"
echo "UNet3D Pure vs DLIO Comparison Pipeline"
echo "============================================"
echo "Config:     $CONFIG"
echo "Batch size: $BATCH_SIZE"
echo "Num steps:  $NUM_STEPS"
echo "Run name:   $RUN_NAME"
echo "Output:     $OUTPUT_DIR"
echo ""

# ── Step 1: Pure PyTorch training ────────────────────────────────────────────
echo "============================================"
echo "STEP 1: Pure PyTorch UNet3D Training"
echo "============================================"

rm -f unet3d_pure*.pfw unet3d_pure*.pfw.gz

$PYTHON "$SCRIPT_DIR/unet3d_pure.py" \
    --batch-size "$BATCH_SIZE" \
    --num-steps "$NUM_STEPS" \
    --trace-name unet3d_pure

PURE_PFW=$(ls -t unet3d_pure.pfw 2>/dev/null | head -1)
if [ -z "$PURE_PFW" ]; then
    echo "Error: pure training trace not found"
    exit 1
fi
echo "Pure trace: $PURE_PFW"
echo ""

# ── Step 2: DLIO dataloader-only ─────────────────────────────────────────────
echo "============================================"
echo "STEP 2: DLIO Dataloader-Only (nocompute)"
echo "============================================"

cd "$BENCH_DIR"
$PYTHON run_benchmark_suite.py "${RUN_NAME}" \
    --config "$CONFIG" \
    --dataloader-only

# Find the DLIO output trace
HYDRA_DIR="$DLIO_DIR/hydra_log/unet3d"
DLIO_RUN_DIR="$HYDRA_DIR/${RUN_NAME}_dataloader_only"
DLIO_PFW=$(find "$DLIO_RUN_DIR" -name "trace-0-of-*.pfw" 2>/dev/null | head -1)

if [ -z "$DLIO_PFW" ]; then
    echo "Warning: DLIO trace not found in $DLIO_RUN_DIR"
    ls -la "$DLIO_RUN_DIR"/ 2>/dev/null || echo "  (dir not found)"
    DLIO_ARGS=""
else
    echo "DLIO trace: $DLIO_PFW"
    DLIO_ARGS="--dlio $DLIO_PFW --dlio-labels DLIO-dataloader"
fi
echo ""

# ── Step 3: Plot comparison ──────────────────────────────────────────────────
echo "============================================"
echo "STEP 3: Plotting Comparison"
echo "============================================"

cd "$BENCH_DIR"
$PYTHON scripts/pure_comparison_plot.py \
    --pure "$PURE_PFW" \
    $DLIO_ARGS \
    --output "$OUTPUT_DIR"

echo ""
echo "============================================"
echo "DONE"
echo "============================================"
echo "Pure trace:  $PURE_PFW"
[ -n "$DLIO_PFW" ] && echo "DLIO trace:  $DLIO_PFW"
echo "Plots:       $OUTPUT_DIR/"

#!/bin/bash
# Fidelity validation experiment (Section 4.2).
#
# Compares native PyTorch training against DLIO with compute=True + pytorch
# data loader to verify that DLIO faithfully reproduces training behavior.
#
# Steps:
#   1. Run resnet50_pure.py (native PyTorch, real data from disk)
#   2. Run DLIO with compute=True, communication=True, pytorch data loader
#   3. Plot fidelity comparison (forward, backward, compute, iteration time)
#
# Usage:
#   bash scripts/run_fidelity.sh [--num-steps N] [--config CONFIG]
#   bash scripts/run_fidelity.sh --num-steps 50 --config resnet_h100
set -e

# ── Parse arguments ──────────────────────────────────────────────────────────
NUM_STEPS=20
CONFIG="resnet_h100"
BATCH_SIZE=50
DATA_DIR="/home/dlio/dlio_shared/dlio_benchmark/new_data/resnet40/train"
OUTPUT_DIR="results/fidelity"

while [[ $# -gt 0 ]]; do
    case $1 in
        --num-steps)   NUM_STEPS="$2";   shift 2 ;;
        --config)      CONFIG="$2";      shift 2 ;;
        --batch-size)  BATCH_SIZE="$2";  shift 2 ;;
        --data-dir)    DATA_DIR="$2";    shift 2 ;;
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

RUN_NAME="fidelity_$(date +%Y%m%d_%H%M%S)"

echo "============================================"
echo "Fidelity Validation Experiment (Sec 4.2)"
echo "============================================"
echo "Config:     $CONFIG"
echo "Data dir:   $DATA_DIR"
echo "Batch size: $BATCH_SIZE"
echo "Num steps:  $NUM_STEPS"
echo "Run name:   $RUN_NAME"
echo "Output:     $OUTPUT_DIR"
echo ""

# ── Step 1: Pure PyTorch training (native) ───────────────────────────────────
echo "============================================"
echo "STEP 1: Native PyTorch Training"
echo "============================================"

rm -f resnet50_pure*.pfw resnet50_pure*.pfw.gz

$PYTHON "$SCRIPT_DIR/resnet50_pure.py" \
    --data-dir "$DATA_DIR" \
    --batch-size "$BATCH_SIZE" \
    --num-steps "$NUM_STEPS" \
    --trace-name resnet50_pure

PURE_PFW=$(ls -t resnet50_pure.pfw 2>/dev/null | head -1)
if [ -z "$PURE_PFW" ]; then
    echo "Error: pure training trace not found"
    exit 1
fi
echo "Pure trace: $PURE_PFW"
echo ""

# ── Step 2: DLIO with compute + pytorch data loader ─────────────────────────
echo "============================================"
echo "STEP 2: DLIO (compute=True, pytorch loader)"
echo "============================================"

cd "$BENCH_DIR"

# Update config: pytorch loader, compute=True
CONFIG_PATH="$BENCH_DIR/configs/${CONFIG}.yaml"
DLIO_CONFIG_PATH="$DLIO_DIR/dlio_benchmark/configs/workload/${CONFIG}.yaml"

# Save original config
cp "$CONFIG_PATH" "${CONFIG_PATH}.bak"

# Set pytorch loader, compute=True, communication=True
sed -i "s/\(data_loader:\s*\)\w\+/\1pytorch/" "$CONFIG_PATH"
sed -i "s/\(communication:\s*\)\w\+/\1True/" "$CONFIG_PATH"
sed -i "s/\(compute:\s*\)\w\+/\1True/" "$CONFIG_PATH"
cp "$CONFIG_PATH" "$DLIO_CONFIG_PATH"

# Record which dirs exist before
HYDRA_DIR="$DLIO_DIR/hydra_log/resnet50"
mkdir -p "$HYDRA_DIR"
EXISTING_DIRS=$(ls "$HYDRA_DIR" 2>/dev/null | sort)

# Run DLIO
export WORKLOAD="$CONFIG"
cd "$DLIO_DIR"
$CONDA_ENV_PATH/bin/dlio_benchmark \
    --config-dir dlio_benchmark/configs \
    workload=$CONFIG \
    ++workload.workflow.generate_data=False \
    ++workload.workflow.train=True \
    ++workload.train.epochs=1

# Find the new output directory
NEW_DIRS=$(comm -13 <(echo "$EXISTING_DIRS") <(ls "$HYDRA_DIR" 2>/dev/null | sort))
DLIO_RUN_DIR=""
if [ -n "$NEW_DIRS" ]; then
    LATEST=$(echo "$NEW_DIRS" | tail -1)
    DLIO_RUN_DIR="$HYDRA_DIR/$LATEST"
    # Rename to something descriptive
    RENAMED="$HYDRA_DIR/${RUN_NAME}_dlio_compute"
    if [ -d "$RENAMED" ]; then rm -rf "$RENAMED"; fi
    mv "$DLIO_RUN_DIR" "$RENAMED"
    DLIO_RUN_DIR="$RENAMED"
    echo "DLIO output: $DLIO_RUN_DIR"
fi

# Restore original config
cd "$BENCH_DIR"
mv "${CONFIG_PATH}.bak" "$CONFIG_PATH"
cp "$CONFIG_PATH" "$DLIO_CONFIG_PATH"

# Find trace
DLIO_PFW=""
if [ -n "$DLIO_RUN_DIR" ]; then
    DLIO_PFW=$(find "$DLIO_RUN_DIR" -name "trace-0-of-*.pfw" 2>/dev/null | head -1)
fi

if [ -z "$DLIO_PFW" ]; then
    echo "Warning: DLIO trace not found in $DLIO_RUN_DIR"
    echo "Available files:"
    ls -la "$DLIO_RUN_DIR"/ 2>/dev/null || echo "  (dir not found)"
    DLIO_ARGS=""
else
    echo "DLIO trace: $DLIO_PFW"
    DLIO_ARGS="--dlio $DLIO_PFW --dlio-labels DLIO-compute"
fi
echo ""

# ── Step 3: Plot fidelity comparison ─────────────────────────────────────────
echo "============================================"
echo "STEP 3: Plotting Fidelity Comparison"
echo "============================================"

cd "$BENCH_DIR"
$PYTHON scripts/fidelity_plot.py \
    --pure "$PURE_PFW" \
    $DLIO_ARGS \
    --output "$OUTPUT_DIR"

echo ""
echo "============================================"
echo "DONE - Fidelity Validation"
echo "============================================"
echo "Pure trace:  $PURE_PFW"
[ -n "$DLIO_PFW" ] && echo "DLIO trace:  $DLIO_PFW"
echo "Plots:       $OUTPUT_DIR/"
echo "DLIO run:    $DLIO_RUN_DIR"

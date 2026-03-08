#!/bin/bash
#
# run_analysis.sh - Automated PFW Analysis Pipeline
#
# This script runs the complete analysis pipeline:
#   1. compare_dist.py - Compare distributions across multiple inputs
#   2. analyze_interference.py - Analyze interference patterns for each input
#   3. compare_dist_interference.py - Combine raw and interference data
#
# Usage:
#   ./run_analysis.sh <run_name> <input_x> <input_y1> [input_y2] [input_y3] ...
#
# Example:
#   ./run_analysis.sh my_experiment /path/to/x /path/to/y1 /path/to/y2
#

set -e  # Exit on error
set -u  # Exit on undefined variable

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored messages
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to print usage
usage() {
    cat << EOF
Usage: $0 [--no-ylim] [-ox] <run_name> <input_x> <input_y1> [input_y2] [input_y3] ...

Arguments:
  --no-ylim   Optional flag to disable automatic y-axis limits on plots
  -ox         Optional flag to remove extreme upper outliers (>3x median)
  run_name    Name for this analysis run (used for output directories)
  input_x     Path to the first input (baseline/raw data)
  input_y1    Path to the second input
  input_y2+   Additional inputs (optional)

Example:
  $0 load_mem_analysis \\
     /path/to/baseline \\
     /path/to/experiment1 \\
     /path/to/experiment2

  # With no-ylim flag:
  $0 --no-ylim load_mem_analysis \\
     /path/to/baseline \\
     /path/to/experiment1

This will:
  1. Run compare_dist.py to compare all inputs
  2. Run analyze_interference.py on input_x
  3. Run compare_dist_interference.py to combine results

Output directories:
  - plots/<run_name>/                    # compare_dist.py outputs
  - plots/<run_name>_interference/       # analyze_interference.py outputs
  - plots/<run_name>_combined/           # compare_dist_interference.py outputs
EOF
    exit 1
}

# Parse optional flags
NO_YLIM_FLAG=""
REMOVE_OUTLIERS_FLAG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-ylim)
            NO_YLIM_FLAG="--no-ylim"
            shift
            ;;
        -ox|--remove-outliers)
            REMOVE_OUTLIERS_FLAG="-ox"
            shift
            ;;
        *)
            break
            ;;
    esac
done

echo "Using no-ylim flag: $NO_YLIM_FLAG"

# Check minimum arguments
if [ $# -lt 3 ]; then
    print_error "Insufficient arguments"
    usage
fi

# Parse arguments
RUN_NAME="$1"
shift
INPUT_X="$1"
shift
INPUTS_Y=("$@")

# Validate inputs exist
print_info "Validating inputs..."
if [ ! -e "$INPUT_X" ]; then
    print_error "Input X not found: $INPUT_X"
    exit 1
fi
print_success "Input X found: $INPUT_X"

for input_y in "${INPUTS_Y[@]}"; do
    if [ ! -e "$input_y" ]; then
        print_error "Input not found: $input_y"
        exit 1
    fi
    print_success "Input found: $input_y"
done

# Define output directories
COMPARE_OUTPUT="plots/${RUN_NAME}"
INTERFERENCE_OUTPUT="${RUN_NAME}_interference"
COMBINED_OUTPUT="plots/${RUN_NAME}_combined"

print_info "Output directories:"
print_info "  - Compare: $COMPARE_OUTPUT"
print_info "  - Interference: plots/$INTERFERENCE_OUTPUT"
print_info "  - Combined: $COMBINED_OUTPUT"

# Activate conda environment if needed
if command -v conda &> /dev/null; then
    print_info "Activating conda environment 'dlio'..."
    eval "$(conda shell.bash hook)"
    conda activate dlio || print_warning "Could not activate conda environment 'dlio'"
fi

# ============================================================================
# STEP 1: Run compare_dist.py
# ============================================================================
print_info ""
print_info "========================================================================"
print_info "STEP 1: Running compare_dist.py"
print_info "========================================================================"
print_info "Command: python3 compare_dist.py $RUN_NAME $INPUT_X ${INPUTS_Y[*]} $NO_YLIM_FLAG $REMOVE_OUTLIERS_FLAG"

if python3 compare_dist.py "$RUN_NAME" "$INPUT_X" "${INPUTS_Y[@]}" $NO_YLIM_FLAG $REMOVE_OUTLIERS_FLAG; then
    print_success "compare_dist.py completed successfully"
else
    print_error "compare_dist.py failed with exit code $?"
    exit 1
fi

# ============================================================================
# STEP 2: Run analyze_interference.py on INPUT_X
# ============================================================================
print_info ""
print_info "========================================================================"
print_info "STEP 2: Running analyze_interference.py on INPUT_X"
print_info "========================================================================"
print_info "Command: python3 analyze_interference.py -o $INTERFERENCE_OUTPUT $INPUT_X"

if python3 analyze_interference.py -o "$INTERFERENCE_OUTPUT" "$INPUT_X"; then
    print_success "analyze_interference.py completed successfully"
else
    print_error "analyze_interference.py failed with exit code $?"
    exit 1
fi

# ============================================================================
# STEP 3: Run compare_dist_interference.py
# ============================================================================
print_info ""
print_info "========================================================================"
print_info "STEP 3: Running compare_dist_interference.py"
print_info "========================================================================"
print_info "Command: python3 compare_dist_interference.py -o $COMBINED_OUTPUT $COMPARE_OUTPUT plots/$INTERFERENCE_OUTPUT $NO_YLIM_FLAG"

if python3 compare_dist_interference.py -o "$COMBINED_OUTPUT" "$COMPARE_OUTPUT" "plots/$INTERFERENCE_OUTPUT" $NO_YLIM_FLAG; then
    print_success "compare_dist_interference.py completed successfully"
else
    print_error "compare_dist_interference.py failed with exit code $?"
    exit 1
fi

# ============================================================================
# SUMMARY
# ============================================================================
print_info ""
print_info "========================================================================"
print_success "ANALYSIS PIPELINE COMPLETED SUCCESSFULLY"
print_info "========================================================================"
print_info ""
print_info "Results:"
print_info "  1. Distribution comparison: $COMPARE_OUTPUT/"
print_info "  2. Interference analysis:   plots/$INTERFERENCE_OUTPUT/"
print_info "  3. Combined analysis:       $COMBINED_OUTPUT/"
print_info ""
print_info "Key outputs:"
print_info "  - Boxplots: $COMPARE_OUTPUT/*_boxplot.png"
print_info "  - Violin plots: $COMPARE_OUTPUT/*_violinplot.png"
print_info "  - Summary table: $COMPARE_OUTPUT/summary.txt"
print_info "  - Interference plots: plots/$INTERFERENCE_OUTPUT/*_overlaps.png"
print_info "  - Combined plots: $COMBINED_OUTPUT/*_boxplot.png"
print_info "  - Summary: $COMBINED_OUTPUT/combined_summary.txt"
print_info ""

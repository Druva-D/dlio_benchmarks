#!/bin/bash
# Shared DLIO runtime library paths.

CODL_ROOT="${CODL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DLIO_BENCHMARK_DIR="${DLIO_BENCHMARK_DIR:-$(dirname "$CODL_ROOT")/dlio_benchmark}"
DLIO_DATA_DIR="${DLIO_DATA_DIR:-$DLIO_BENCHMARK_DIR/new_data}"
CONDA_BASE_PATH="${CONDA_BASE_PATH:-$(conda info --base)}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-dlio}"
CONDA_ENV_PATH="${CONDA_ENV_PATH:-$CONDA_BASE_PATH/envs/$CONDA_ENV_NAME}"
PYTHON_VERSION=$("$CONDA_ENV_PATH/bin/python" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
SITE_PACKAGES_PATH="$CONDA_ENV_PATH/lib/$PYTHON_VERSION/site-packages"
NVIDIA_PKG_PATH="$SITE_PACKAGES_PATH/nvidia"
TORCH_LIB_PATH="$SITE_PACKAGES_PATH/torch/lib"
DFTRACER_LIB_PATH="$SITE_PACKAGES_PATH/dftracer/lib"
NVIDIA_LIB_PATHS=$(find "$NVIDIA_PKG_PATH" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="$DFTRACER_LIB_PATH:$TORCH_LIB_PATH:${NVIDIA_LIB_PATHS}${LD_LIBRARY_PATH:-}"

#!/bin/bash
# Setup script for DLIO benchmark environment
# Clones and installs dlio_benchmark repo
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED_DIR="$(dirname "$SCRIPT_DIR")"

DLIO_REPO="https://github.com/Druva-D/dlio_benchmark"
DLIO_BRANCH="feat/m_analysis"

DLIO_DIR="$SHARED_DIR/dlio_benchmark"

usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --clone             Clone dlio_benchmark repo"
    echo "  --install           Install dlio_benchmark in editable mode"
    echo "  --dlio-branch BR    Branch for dlio_benchmark (default: $DLIO_BRANCH)"
    echo "  --dlio-dir DIR      Target directory for dlio_benchmark (default: $DLIO_DIR)"
    echo "  --help              Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 --clone --install"
    echo "  $0 --clone --dlio-branch main"
}

clone_dlio() {
    echo "=== Cloning dlio_benchmark ==="
    if [ -d "$DLIO_DIR" ]; then
        echo "  Directory $DLIO_DIR already exists. Pulling latest..."
        cd "$DLIO_DIR"
        git fetch origin
        git checkout "$DLIO_BRANCH" 2>/dev/null || git checkout -b "$DLIO_BRANCH" "origin/$DLIO_BRANCH"
        git pull origin "$DLIO_BRANCH"
    else
        git clone -b "$DLIO_BRANCH" "$DLIO_REPO" "$DLIO_DIR"
    fi
    echo "  dlio_benchmark ready at $DLIO_DIR (branch: $DLIO_BRANCH)"
}

install_dlio() {
    echo "=== Installing dlio_benchmark ==="
    if [ ! -d "$DLIO_DIR" ]; then
        echo "Error: dlio_benchmark not found at $DLIO_DIR. Clone it first."
        exit 1
    fi
    cd "$DLIO_DIR"
    pip install -e .
    echo "  dlio_benchmark installed in editable mode"
}

DO_CLONE=0
DO_INSTALL=0

if [ $# -eq 0 ]; then
    usage
    exit 0
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --clone)
            DO_CLONE=1
            ;;
        --install)
            DO_INSTALL=1
            ;;
        --dlio-branch)
            shift; DLIO_BRANCH="$1"
            ;;
        --dlio-dir)
            shift; DLIO_DIR="$1"
            ;;
        --help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
    shift
done

[ "$DO_CLONE" -eq 1 ] && clone_dlio
[ "$DO_INSTALL" -eq 1 ] && install_dlio

echo ""
echo "Setup complete."

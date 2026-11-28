#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
SST2_PYTHON="${SST2_PYTHON:-python}"
SST2_DEVICE="${SST2_DEVICE:-auto}"
SST2_THREADS="${SST2_THREADS:-4}"
SST2_OUTPUT_DIR="${SST2_OUTPUT_DIR:-results/b}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export OMP_NUM_THREADS="$SST2_THREADS"
export MKL_NUM_THREADS="$SST2_THREADS"
export OPENBLAS_NUM_THREADS="$SST2_THREADS"
export MPLBACKEND=Agg

"$SST2_PYTHON" src/train_neural.py --output-dir "$SST2_OUTPUT_DIR" --device "$SST2_DEVICE" --num-threads "$SST2_THREADS"
"$SST2_PYTHON" src/gradient_probe.py --output-dir "$SST2_OUTPUT_DIR" --device "$SST2_DEVICE" --num-threads "$SST2_THREADS"
"$SST2_PYTHON" src/summarize_neural.py --output-dir "$SST2_OUTPUT_DIR"
"$SST2_PYTHON" src/error_analysis.py

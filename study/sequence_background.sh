#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
source_name="$1"
device="$2"
for ((attempt=0;attempt<720;attempt++)); do
  if [[ -f "results/dev/$source_name/core_windows.parquet" ]]; then
    python -u sequence_models.py train "$source_name" --device "$device"
    python -u sequence_models.py dev "$source_name" --device "$device"
    exit 0
  fi
  sleep 5
done
exit 1

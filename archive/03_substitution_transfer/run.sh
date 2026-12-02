#!/usr/bin/env bash
set -eu -o pipefail
out=$1
python_bin=$2
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
mkdir "$out"
exec >>"$out/run.log" 2>&1
trap 'code=$?; echo "exit_code=$code" > "$out/status"; date -u; exit "$code"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "running pid=$$" > "$out/status"
date -u
"$python_bin" -u "$here/experiment.py" --release "$root/scene_regularity_release" \
  --assessment "$here/../claude_assessment/results" --out "$out"

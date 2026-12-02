#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source_name="$1"
prefix="$2"
for ((attempt=0; attempt<480; attempt++)); do
  if [[ -f "data/${prefix}_eng/panel.npz" ]] && python -c 'import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); assert "lane_sds.npy" in z.namelist() and z.testzip() is None' "data/${prefix}_eng/panel.npz" 2>/dev/null; then
    python -u core.py fit "$source_name"
    if [[ "$source_name" == wys ]]; then
      for league in fra ger; do
        for ((check=0;check<480;check++)); do
          if [[ -f "data/wy_$league/panel.npz" ]] && python -c 'import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None' "data/wy_$league/panel.npz" 2>/dev/null; then break; fi
          sleep 5
        done
      done
    fi
    python -u core.py dev "$source_name"
    exit 0
  fi
  sleep 5
done
echo 'Timed out waiting for a complete input panel' >&2
exit 1

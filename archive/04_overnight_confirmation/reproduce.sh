#!/usr/bin/env bash
# Replay the frozen analysis in a new sibling directory, with the original evidence intact.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
dest=$1
test "$(realpath -m "$(dirname "$dest")")" = "$(dirname "$src")"
mkdir "$dest"
dest=$(realpath "$dest")
cp "$src"/*.py "$src"/{run_arm.sh,PROTOCOL.md} "$dest"/
cd "$dest"
mkdir data models logs tables scores
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
release=$(realpath ../../../scene_regularity_release)
cache="$src/data/sb_raw"
python -Bu sb_download.py --cache "$cache"
for c in eng fra; do
    python -Bu sb_prepare.py --cache "$cache" --league "$c" --out "data/sb_$c"
    python -Bu sb_audit.py --cache "$cache" --league "$c" --data "data/sb_$c"
done
for c in eng fra ger; do
    python -Bu wyscout.py --league "$c" --release "$release" --out "data/wy_$c"
done
for provider in sb wy; do
    python -Bu run_replication.py "$provider" > "logs/final_$provider.log" 2>&1
    echo 0 > "logs/final_$provider.exit"
done
for c in eng fra; do
    python -Bu regular_qa.py --data "data/sb_$c" --model models/regular_sb_pass.json --score-dir "scores/sb_${c}_pass/regular" --out "logs/qa_regular_sb_$c.json"
done
python -Bu subshift_qa.py --data data --sb-model models/subshift_sb_pass.json --out subshift_qa_results.json
for m in pass all; do
    python -Bu compare.py --provider wy --leagues eng fra ger --mark "$m" --out "tables/bridge_$m.csv"
done
python -Bu compare.py --provider sb --leagues eng fra --mark pass --out tables/statsbomb_pass.csv
python -Bu check_and_freeze.py
python -Bu confirm.py

#!/usr/bin/env bash
# Re-run every diagnostic of this assessment on CPU (about 25 minutes in total).
# Usage, from any directory:  run_checks.sh <football root> <new output directory>
# Reads only England_train (266 games) and France/Germany matches kicked off before 2018-01-01.
set -euo pipefail
ROOT=$1
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
RAW=$ROOT/scene_regularity_release/data/raw/matches
PROC=$ROOT/scene_regularity_release/data/processed
export OPENBLAS_NUM_THREADS=1
mkdir "$OUT"
python3 -B "$HERE/scripts/restrict_dates.py" --src "$PROC/France_nontest" --before 2018-01-01 --dst "$OUT/France_2017"
python3 -B "$HERE/scripts/restrict_dates.py" --src "$PROC/Germany_nontest" --before 2018-01-01 --dst "$OUT/Germany_2017"
python3 -B "$HERE/scripts/side_oracle.py" --review "$ROOT/onball_participation/ads_research_review" \
  --data "$PROC/England_train" --out "$OUT/side_oracle.json"
python3 -B "$HERE/scripts/sub_pilot.py" --data "$PROC/England_train" --matches "$RAW/matches_England.json" \
  --n-games 266 --out "$OUT/sub_pilot_england.json"
python3 -B "$HERE/scripts/sub_pilot.py" --data "$OUT/France_2017" --matches "$RAW/matches_France.json" \
  --n-games 190 --warmup 76 --score-from 150 --out "$OUT/sub_pilot_france.json"
python3 -B "$HERE/scripts/sub_pilot.py" --data "$OUT/Germany_2017" --matches "$RAW/matches_Germany.json" \
  --n-games 153 --warmup 60 --score-from 117 --out "$OUT/sub_pilot_germany.json"
python3 -B "$HERE/scripts/sub_team_pilot.py" --data "$PROC/England_train" --matches "$RAW/matches_England.json" \
  --n-games 266 --out "$OUT/sub_team_england.json"
python3 -B "$HERE/scripts/kickoff_ipf_pilot.py" --data "$PROC/England_train" --n-games 266 \
  --out "$OUT/kickoff_ipf_england.json"
python3 -B "$HERE/scripts/headroom.py" --review "$ROOT/onball_participation/ads_research_review" \
  --data "$PROC/England_train" --out "$OUT/headroom.json"
python3 -B "$HERE/scripts/actor_headroom.py" --review "$ROOT/onball_participation/ads_research_review" \
  --data "$PROC/England_train" --out "$OUT/actor_headroom.json"
python3 -B "$HERE/scripts/shot_pilot.py" --review "$ROOT/onball_participation/ads_research_review" \
  --data "$PROC/England_train" --out "$OUT/shot_pilot.json"
python3 -B "$HERE/scripts/actor_resolution_pilot.py" --review "$ROOT/onball_participation/ads_research_review" \
  --data "$PROC/England_train" --out "$OUT/actor_resolution.json"
rm -r "$OUT/France_2017" "$OUT/Germany_2017"

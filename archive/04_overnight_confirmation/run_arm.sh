#!/usr/bin/env bash
# One model family and one action definition. Explicit fit/score stages for reproducibility.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
phase=$1
family=$2
provider=$3
mark=$4
shift 4
src=wys
fit_start=2017-10-01
split=2017-11-01
eval_start=2017-12-01
eval_stop=2018-01-01
if [[ $provider == sb ]]; then
    src=sb
    fit_start=2015-12-01
    split=2016-01-01
    eval_start=2016-02-01
    eval_stop=2016-06-01
fi
model="models/${family}_${provider}_${mark}.json"
if [[ $phase == fit ]]; then
    if [[ $family == regular ]]; then
        python -Bu regular.py fit --data "data/${provider}_eng" --source "$src" --mark "$mark" --out "$model"
    elif [[ $family == subshift ]]; then
        python -Bu subshift.py fit --data "data/${provider}_eng" --provider "$provider" --marks "$mark" --start "$fit_start" --split "$split" --stop "$eval_start" --out "$model"
    else
        python -Bu uncertainty.py fit --data "data/${provider}_eng" --mark "$mark" --windows "models/regular_${provider}_${mark}_windows.parquet" --out "$model"
    fi
elif [[ $phase == score ]]; then
    country=$1
    if [[ $country == ita || $country == esp ]]; then
        test -f models/CONFIRMATION_FREEZE.json
        eval_stop=2018-03-01
    fi
    folder="scores/${provider}_${country}_${mark}/$family"
    mkdir -p "$folder"
    if [[ $family == regular ]]; then
        python -Bu regular.py score --data "data/${provider}_${country}" --source "$src" --mark "$mark" --model "$model" --start "$eval_start" --stop "$eval_stop" --out "$folder"
    elif [[ $family == subshift ]]; then
        python -Bu subshift.py score --data "data/${provider}_${country}" --provider "$provider" --marks "$mark" --frozen "$model" --start "$eval_start" --stop "$eval_stop" --out "$folder"
    else
        python -Bu uncertainty.py score --data "data/${provider}_${country}" --mark "$mark" --windows "scores/${provider}_${country}_${mark}/regular/regular_windows.parquet" --model "$model" --out "$folder"
    fi
else
    exit 2
fi

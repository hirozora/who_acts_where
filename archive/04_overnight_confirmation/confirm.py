"""Release Italy and Spain together after the numerical and temporal audit passes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import subprocess
import sys
from datetime import datetime, timezone

from run_development import run

HERE=Path(__file__).resolve().parent
RELEASE=HERE.parents[2]/"scene_regularity_release"


def extract(country):
    subprocess.run([sys.executable,"wyscout.py","--league",country,"--release",str(RELEASE),"--out","data/wy_"+country],check=True,cwd=HERE)


def score(family,country,mark):
    run("score",family,"wy",mark,country)
    if family=="regular":
        run("score","uncertainty","wy",mark,country)


if __name__=="__main__":
    os.chdir(HERE)
    assert (HERE/"models/CONFIRMATION_FREEZE.json").is_file()
    start=HERE/"logs/confirmation.started"
    with start.open("x") as f:
        f.write(datetime.now(timezone.utc).isoformat()+"\n")
    with ThreadPoolExecutor(max_workers=4) as jobs:
        for result in [jobs.submit(extract,c) for c in ("ita","esp")]: result.result()
        branches=[jobs.submit(score,f,c,m) for f in ("regular","subshift") for m in ("pass","all") for c in ("ita","esp")]
        for result in as_completed(branches): result.result()
    for mark in ("pass","all"):
        subprocess.run([sys.executable,"compare.py","--provider","wy","--leagues","ita","esp","--mark",mark,"--out",f"tables/final_{mark}.csv"],check=True)

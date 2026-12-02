"""Copy a league's actions/onpitch tables restricted to matches kicked off before a date.

Used to keep the substitution pilot inside the already-explored months (Aug-Dec 2017)
of France and Germany; Italy, Spain and all 2018 dates stay untouched.
"""
import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--src", type=Path, required=True, help="processed <League>_nontest directory")
parser.add_argument("--before", required=True, help="UTC date, e.g. 2018-01-01")
parser.add_argument("--dst", type=Path, required=True)
args = parser.parse_args()

cut = pd.Timestamp(args.before, tz="UTC").timestamp()
a = pd.read_parquet(args.src / "actions.parquet")
r = pd.read_parquet(args.src / "onpitch.parquet")
keep = a.loc[a.kickoff < cut, "match_id"].unique()
args.dst.mkdir(parents=True, exist_ok=False)
a[a.match_id.isin(keep)].to_parquet(args.dst / "actions.parquet")
r[r.match_id.isin(keep)].to_parquet(args.dst / "onpitch.parquet")
print(len(keep), "matches written to", args.dst)

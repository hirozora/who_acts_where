"""How much room is left in the 'who' part (actor shares) of the joint forecast?

Reuses window_joint.py's actor-rate model on the same England_train panel:
  pre-match rate  r_i = (prior count + s * club-role rate) / (prior minutes + s)
  in-match rate       (prefix count + s' * r_i) / (prefix minutes on pitch + s')
  probability         (1 - P_OTHER) * rate_i / sum of rates in the team window
Adds a NON-CAUSAL reference: the same update using the player's actions and on-pitch
minutes in the REST of the match (outside the prefix and the target window: remaining
first-half minutes and the second half, match minutes 45-90), with and without the prefix.
Scored on named active players' future actions (the OTHER mass is identical in all models).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--review", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.review))
from window_roles import panel  # noqa: E402
from window_joint import add_rates_and_other  # noqa: E402

raw, a, _ = panel(args.data)
rates, others, _ = add_rates_and_other(raw, args.data)
keys = ["game", "team", "cut"]
gr = raw.groupby(keys, sort=True).ngroup().to_numpy()
act = raw.active.to_numpy()
active = raw[act].reset_index(drop=True)
gi = gr[act]
ng = gi.max() + 1
query = active[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
assert len(query) == ng
po = np.array([others[q][0] for q in query.itertuples(index=False, name=None)])
c, m, rr, recent_exp = np.array(
    [rates[q] for q in active[keys + ["player"]].itertuples(index=False, name=None)]).T
prefix_n = a["hist"][act].sum(1)
counts = a["outcome"][act].sum(1)

# rest-of-match counts and on-pitch minutes
acts = pd.read_parquet(args.data / "actions.parquet",
                       columns=["match_id", "period", "event_sec", "team_id", "player_id"])
roster = pd.read_parquet(args.data / "onpitch.parquet")
ros = {(r.match_id, r.team_id, r.player_id): r for r in roster.itertuples(index=False)}
rest_n = {}
for cut in (15, 30):
    lo, hi = 60 * cut - 900, 60 * cut + 900
    keep = (acts.period == "2H") | ~((acts.event_sec >= lo) & (acts.event_sec < hi))
    for key, n in acts[keep].groupby(["match_id", "team_id", "player_id"]).size().items():
        rest_n[(*key, cut)] = float(n)


def minutes_on(r, start, end):
    if r.card_period == 0:
        red = r.card_sec / 60
    elif r.card_period == 1:
        red = 45 + r.card_sec / 60
    else:
        red = np.inf
    return max(0.0, min(end, r.sub_end, red) - max(start, r.start))


R_n, R_m = [], []
for g, t, p, cut in active[["game", "team", "player", "cut"]].itertuples(index=False, name=None):
    r = ros[(g, t, p)]
    R_n.append(rest_n.get((g, t, p, cut), 0.0))
    R_m.append(minutes_on(r, 0, cut - 15) + minutes_on(r, cut + 15, 45) + minutes_on(r, 45, 90))
R_n, R_m = np.array(R_n), np.array(R_m)

cal = active.block.eq("cal").to_numpy()
score = active.block.eq("score").to_numpy()


def prob(rate):
    return (1 - po[gi]) * rate / np.bincount(gi, weights=rate, minlength=ng)[gi]


def loss(rate, mask):
    return -np.dot(counts[mask], np.log(prob(rate)[mask]))


s_pre = min((20, 45, 90, 180, 360, 720), key=lambda s: loss((c + s * rr) / (m + s), cal))
rp = (c + s_pre * rr) / (m + s_pre)


def updated(n, minutes):
    best = min((5, 10, 20, 40, 80, 160, 320),
               key=lambda s: loss((n + s * rp) / (minutes + s), cal))
    return best, (n + best * rp) / (minutes + best)


s_live, live = updated(prefix_n, recent_exp)
s_rest, rest = updated(R_n, R_m)
s_both, both = updated(R_n + prefix_n, R_m + recent_exp)
models = dict(pre=rp, inmatch=live, rest=rest, rest_prefix=both)
per_row = {k: -counts * np.log(prob(v)) for k, v in models.items()}

games, gidx = np.unique(active.game[score], return_inverse=True)
W = np.random.default_rng(20261202).multinomial(len(games), np.full(len(games), 1 / len(games)), size=5000)
den = np.bincount(gidx, weights=counts[score], minlength=len(games))


def gain(old, new):
    num = np.bincount(gidx, weights=(per_row[old] - per_row[new])[score], minlength=len(games))
    s = (W @ num) / (W @ den)
    return dict(gain=float(num.sum() / den.sum()), ci95=np.quantile(s, [0.025, 0.975]).round(5).tolist())


report = dict(
    note=__doc__,
    pseudo=dict(pre_minutes=s_pre, inmatch=s_live, rest=s_rest, rest_prefix=s_both),
    named_actions=int(den.sum()),
    nll_named_actor={k: float(v[score].sum() / den.sum()) for k, v in per_row.items()},
    gains={f"{n}_over_{o}": gain(o, n) for o, n in
           [("pre", "inmatch"), ("inmatch", "rest"), ("inmatch", "rest_prefix")]},
)
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

"""Diagnostic: how much of the in-match zone update is 'knowing today's side'?

Reuses the review's England_train panel (88 warmup / 111 cal / 67 score, cuts 15 and 30,
prefix = previous 15 min with 2 s embargo, target = next 15 min, first half only).

Adds an ORACLE proxy for the information on a team sheet: each player's dominant lateral lane
today, measured on his events OUTSIDE the prefix and the target window (rest of the 1st half
plus the whole 2nd half). It uses no prefix and no target events, but it is not available at
the query time; it stands in for "the analyst knows today's side from the line-up".

Models (zone given true actor, active players, scoring block):
  pre        : personal pre-match profile (review's choice: entire history, pseudo 20)
  inmatch    : review's self_only update, norm(20*pre + prefix counts)
  side       : pre tilted toward today's dominant lane: pre(z)*exp(theta_rel*[lane(z)==s]),
               rel = (s equals / differs from the pre-match dominant lane); 2 params fit on cal
  side_in    : in-match update applied on top of side, pseudo selected on cal
  restlat    : lateral distribution from the rest of the match (shrunk to pre), depth|lane from pre
               (stronger oracle: today's lateral usage, not just the side label)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

parser = argparse.ArgumentParser()
parser.add_argument("--review", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--min-rest", type=int, default=5)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.review))
from window_roles import panel, fit_zone_models, norm, scoreprob  # noqa: E402

meta, a, _ = panel(args.data)
configs, probs = fit_zone_models(meta, a)
y, hist = a["outcome"], a["hist"]
pre, inm = probs["personal_pregame"], probs["self_only"]
assert configs["personal_prior"] == ("entire", 20) or list(configs["personal_prior"]) == ["entire", 20]

acts = pd.read_parquet(args.data / "actions.parquet",
                       columns=["match_id", "period", "event_sec", "team_id", "player_id", "zone"])
acts["lane"] = acts.zone % 3

# rest-of-match lane counts per (match, team, player, cut)
rest = {}
for cut in (15, 30):
    lo, hi = 60 * cut - 900, 60 * cut + 900
    keep = (acts.period == "2H") | ~((acts.event_sec >= lo) & (acts.event_sec < hi))
    c = acts[keep].groupby(["match_id", "team_id", "player_id", "lane"]).size().unstack(fill_value=0)
    c = c.reindex(columns=[0, 1, 2], fill_value=0)
    for key, row in zip(c.index, c.to_numpy(float)):
        rest[(*key, cut)] = row
R = np.stack([rest.get((g, t, p, c), np.zeros(3)) for g, t, p, c in
              zip(meta.game, meta.team, meta.player, meta.cut)])

lane_of_zone = np.arange(9) % 3
pre_lat = np.stack([pre[:, lane_of_zone == l].sum(1) for l in range(3)], 1)
pre_dom = pre_lat.argmax(1)
has_side = R.sum(1) >= args.min_rest
side_lane = np.where(has_side, R.argmax(1), -1)
differs = has_side & (side_lane != pre_dom)

cal = (meta.block == "cal").to_numpy() & meta.active.to_numpy()
test = (meta.block == "score").to_numpy() & meta.active.to_numpy()
goal = y.sum(1)


def tilt(theta):
    t_same, t_diff = theta
    on =(lane_of_zone[None, :] == side_lane[:, None]) & has_side[:, None]
    amount = np.where(differs, t_diff, t_same)[:, None]
    w = np.where(on, np.exp(amount), 1.0)
    return norm(pre * w)


def cal_loss(theta):
    return scoreprob(tilt(theta), y)[cal].sum()


fit = minimize(cal_loss, x0=[0.5, 1.0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-3))
side = tilt(fit.x)


def best_update(base):
    best = None
    for b in (2, 5, 10, 20, 40, 80, 160, 320):
        p = norm(b * base + hist)
        s = scoreprob(p, y)[cal].sum()
        if best is None or s < best[0]:
            best = (s, b, p)
    return best[1], best[2]


b_side_in, side_in = best_update(side)

# stronger oracle: today's lateral usage from the rest of the match, shrunk to pre lateral
depth_given_lane = pre / pre_lat[:, lane_of_zone]


def restlat(k):
    lat = (R + k * pre_lat) / (R.sum(1, keepdims=True) + k)
    return lat[:, lane_of_zone] * depth_given_lane


best_k = min((2, 5, 10, 20, 40, 80), key=lambda k: scoreprob(restlat(k), y)[cal].sum())
rl = restlat(best_k)
b_rl_in, rl_in = best_update(rl)

models = dict(pre=pre, inmatch=inm, side=side, side_in=side_in, restlat=rl, restlat_in=rl_in)
loss = {k: scoreprob(p, y) for k, p in models.items()}

scored = test & (goal > 0)
games, gidx = np.unique(meta.game[scored], return_inverse=True)
ng = len(games)
W = np.random.default_rng(20261202).multinomial(ng, np.full(ng, 1 / ng), size=5000)


def per_match(v, mask):
    return np.bincount(gidx, weights=np.where(mask[scored], v[scored], 0.0), minlength=ng)


def summarize(mask):
    tot = per_match(goal, mask)
    out = dict(actions=int(tot.sum()), rows=int((mask & scored).sum()),
               nll={k: float(per_match(l, mask).sum() / tot.sum()) for k, l in loss.items()})

    def gain(old, new):
        d = per_match(loss[old] - loss[new], mask)
        s = (W @ d) / (W @ tot)
        return dict(gain=float(d.sum() / tot.sum()), ci95=np.quantile(s, [0.025, 0.975]).round(5).tolist())

    out["gains"] = {f"{new}_over_{old}": gain(old, new) for old, new in [
        ("pre", "inmatch"), ("pre", "side"), ("side", "side_in"), ("inmatch", "side_in"),
        ("pre", "restlat"), ("restlat", "restlat_in")]}
    return out


report = dict(
    note=__doc__,
    fitted=dict(theta_same=float(fit.x[0]), theta_diff=float(fit.x[1]), side_in_pseudo=b_side_in,
                restlat_k=best_k, restlat_in_pseudo=b_rl_in, min_rest_events=args.min_rest),
    share=dict(
        rows_with_side=float(has_side[scored].mean()),
        actions_side_differs_from_usual=float(goal[scored & differs].sum() / goal[scored].sum()),
    ),
    all=summarize(np.ones(len(meta), bool)),
    side_same_as_usual=summarize(has_side & ~differs),
    side_differs_from_usual=summarize(differs),
    no_side_info=summarize(~has_side),
)
for c in (15, 30):
    report[f"cut{c}"] = summarize((meta.cut == c).to_numpy())
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

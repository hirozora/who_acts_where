"""How much room is left for a better estimator of a player's zones today?

Same panel as side_oracle.py (England_train; 88 warm-up / 111 calibration / 67 scoring;
cuts 15 and 30; prefix = previous 15 min with a 2 s embargo; target = next 15 min).
Non-causal reference: the player's full 9-zone counts from the REST of the match
(outside the prefix and the target window: remaining first-half minutes plus the whole
second half). No causal model can see these counts; adding them to the pre-match profile
and the prefix shows how far even near-perfect knowledge of "how he plays today" would
move the zone NLL. A better causal estimator using the same prefix can only close part of
the gap between `inmatch` and these references.

Models (zone given the true actor, active players):
  pre          personal pre-match profile (review's choice: entire history, pseudo 20)
  inmatch      review's self_only: norm(20 * pre + prefix)
  rest         norm(b * pre + rest-of-match counts), b chosen on calibration
  rest_prefix  norm(b * pre + rest-of-match counts + prefix), b chosen on calibration
  two_axis_*   lanes and depth-within-lane updated with separate pseudo-counts (the
               review's two-axis structure), from the prefix only (causal) or from the
               rest of the match plus the prefix (non-causal reference)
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
from window_roles import panel, fit_zone_models, norm, scoreprob  # noqa: E402

meta, a, _ = panel(args.data)
configs, probs = fit_zone_models(meta, a)
assert list(configs["personal_prior"]) == ["entire", 20]
y, hist = a["outcome"], a["hist"]
pre, inm = probs["personal_pregame"], probs["self_only"]

acts = pd.read_parquet(args.data / "actions.parquet",
                       columns=["match_id", "period", "event_sec", "team_id", "player_id", "zone"])
rest = {}
for cut in (15, 30):
    lo, hi = 60 * cut - 900, 60 * cut + 900
    keep = (acts.period == "2H") | ~((acts.event_sec >= lo) & (acts.event_sec < hi))
    c = acts[keep].groupby(["match_id", "team_id", "player_id", "zone"]).size().unstack(fill_value=0)
    c = c.reindex(columns=range(9), fill_value=0)
    for key, row in zip(c.index, c.to_numpy(float)):
        rest[(*key, cut)] = row
R = np.stack([rest.get((g, t, p, c), np.zeros(9)) for g, t, p, c in
              zip(meta.game, meta.team, meta.player, meta.cut)])

cal = (meta.block == "cal").to_numpy() & meta.active.to_numpy()
test = (meta.block == "score").to_numpy() & meta.active.to_numpy()
goal = y.sum(1)


def chosen(extra):
    grid = (2, 5, 10, 20, 40, 80, 160)
    b = min(grid, key=lambda v: scoreprob(norm(v * pre + extra), y)[cal].sum())
    return b, norm(b * pre + extra)


b_rest, rest_model = chosen(R)
b_both, both_model = chosen(R + hist)

# Same lateral/depth structure as the review's two-axis update: lanes are updated with
# pseudo-count k_lat toward the pre-match lane shares; depth within each lane with k_dep
# toward the pre-match depth-given-lane shares. zone = 3 * depth + lane.
pre3 = pre.reshape(-1, 3, 3)
pre_lane = pre3.sum(1)
pre_depth_given_lane = pre3 / pre_lane[:, None, :]


def two_axis(counts, k_lat, k_dep):
    c3 = counts.reshape(-1, 3, 3)
    lane_counts = c3.sum(1)
    lane = (lane_counts + k_lat * pre_lane) / (lane_counts.sum(1, keepdims=True) + k_lat)
    depth = (c3 + k_dep * pre_depth_given_lane) / (lane_counts[:, None, :] + k_dep)
    return (depth * lane[:, None, :]).reshape(-1, 9)


def chosen_two_axis(counts):
    grid = [(kl, kd) for kl in (2, 5, 10, 20, 40, 80) for kd in (5, 10, 20, 40, 80, 160, 320)]
    kl, kd = min(grid, key=lambda v: scoreprob(two_axis(counts, *v), y)[cal].sum())
    return (kl, kd), two_axis(counts, kl, kd)


k_prefix, axis_prefix = chosen_two_axis(hist)
k_ref, axis_ref = chosen_two_axis(R + hist)
models = dict(pre=pre, inmatch=inm, rest=rest_model, rest_prefix=both_model,
              two_axis_prefix=axis_prefix, two_axis_rest_prefix=axis_ref)
loss = {k: scoreprob(p, y) for k, p in models.items()}

scored = test & (goal > 0)
games, gidx = np.unique(meta.game[scored], return_inverse=True)
W = np.random.default_rng(20261202).multinomial(len(games), np.full(len(games), 1 / len(games)), size=5000)
den = np.bincount(gidx, weights=goal[scored], minlength=len(games))


def gain(old, new):
    num = np.bincount(gidx, weights=(loss[old] - loss[new])[scored], minlength=len(games))
    s = (W @ num) / (W @ den)
    return dict(gain=float(num.sum() / den.sum()), ci95=np.quantile(s, [0.025, 0.975]).round(5).tolist())


report = dict(
    note=__doc__,
    pseudo=dict(rest=b_rest, rest_prefix=b_both, two_axis_prefix=k_prefix, two_axis_rest_prefix=k_ref),
    actions=int(den.sum()),
    nll={k: float(l[scored].sum() / den.sum()) for k, l in loss.items()},
    gains={f"{n}_over_{o}": gain(o, n) for o, n in
           [("pre", "inmatch"), ("inmatch", "rest"), ("inmatch", "rest_prefix"),
            ("inmatch", "two_axis_prefix"), ("two_axis_prefix", "two_axis_rest_prefix")]},
)
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

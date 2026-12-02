"""Does knowing WHERE a player acts today improve forecasting his shots in the next 15 minutes?

Same England_train panel and protocol as window_roles.py / window_joint.py (88 warm-up /
111 calibration / 67 scoring matches; cuts 15 and 30 of the first half; prefix = previous
15 minutes with a 2 s embargo; target = next 15 minutes). Target: each active named
player's number of shots in the target window.

All variants share the same expected number of on-ball actions for the player,
    E[actions_i] = alpha * (team actions in the prefix) * share_i,
with share_i the review's in-match actor share (window_joint.py actor model) and alpha a
level factor fitted on calibration per variant. They differ only in shots per action:
  zones_pre     sum_z p_pre(z | i)  * s_i(z)      pre-match zone profile
  zones_live    sum_z p_live(z | i) * s_i(z)      review's in-match zone update (self_only)
  shots_live    (prefix shots_i + k * zones_pre rate) / (prefix actions_i + k)
                direct in-match update of the shot rate, no zones (a volume/rate model)
  zones+shots   (prefix shots_i + k * zones_live rate) / (prefix actions_i + k)
s_i(z) = player's shots per action in zone z on earlier match days (both halves), shrunk
with pseudo-count kappa to the league rate of his static role in that zone.
Scores: Poisson negative log-likelihood per player-window (log y! dropped, identical across
variants) and Bernoulli log loss for P(at least one shot) = 1 - exp(-lambda).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--review", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

sys.path.insert(0, str(args.review))
from window_roles import panel, fit_zone_models  # noqa: E402
from window_joint import add_rates_and_other  # noqa: E402

raw, a, _ = panel(args.data)
configs, zone_models = fit_zone_models(raw, a)
assert list(configs["personal_prior"]) == ["entire", 20]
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
cal = active.block.eq("cal").to_numpy()
score = active.block.eq("score").to_numpy()


def actor_prob(rate):
    return (1 - po[gi]) * rate / np.bincount(gi, weights=rate, minlength=ng)[gi]


def actor_loss(rate):
    return -np.dot(counts[cal], np.log(actor_prob(rate)[cal]))


s_pre = min((20, 45, 90, 180, 360, 720), key=lambda s: actor_loss((c + s * rr) / (m + s)))
rp = (c + s_pre * rr) / (m + s_pre)
s_live = min((5, 10, 20, 40, 80, 160, 320), key=lambda s: actor_loss((prefix_n + s * rp) / (recent_exp + s)))
share = actor_prob((prefix_n + s_live * rp) / (recent_exp + s_live))
p_pre = zone_models["personal_pregame"][act]
p_live = zone_models["self_only"][act]

acts = pd.read_parquet(args.data / "actions.parquet",
                       columns=["match_id", "kickoff", "period", "event_sec", "team_id", "player_id",
                                "actor_role", "zone", "action"])
acts["shot"] = acts.action.eq("shot").astype(float)
h1 = acts[acts.period == "1H"]
target_shots, prefix_shots, team_prefix = {}, {}, {}
for cut in (15, 30):
    sec = 60 * cut
    tgt = h1[(h1.event_sec >= sec) & (h1.event_sec < sec + 900)]
    pre = h1[(h1.event_sec >= sec - 900) & (h1.event_sec < sec - 2)]
    for k, v in tgt.groupby(["match_id", "team_id", "player_id"]).shot.sum().items():
        target_shots[(*k, cut)] = v
    for k, v in pre.groupby(["match_id", "team_id", "player_id"]).shot.sum().items():
        prefix_shots[(*k, cut)] = v
    for k, v in pre.groupby(["match_id", "team_id"]).size().items():
        team_prefix[(*k, cut)] = float(v)
rows = list(active[["game", "team", "player", "cut"]].itertuples(index=False, name=None))
y = np.array([target_shots.get(r, 0.0) for r in rows])
prefix_sh = np.array([prefix_shots.get(r, 0.0) for r in rows])
team_n = np.array([team_prefix.get((g, t, cut), 0.0) for g, t, _, cut in rows])

# pre-match shots and actions by zone, per player and per league role, strictly earlier days
games = acts[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"])
games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
by_game = {g: d for g, d in acts.groupby("match_id")}
rows_of_game = defaultdict(list)
for i, (g, t, p, _) in enumerate(rows):
    rows_of_game[g].append(i)
A_p, S_p = defaultdict(lambda: np.zeros(9)), defaultdict(lambda: np.zeros(9))
A_r, S_r = defaultdict(lambda: np.zeros(9)), defaultdict(lambda: np.zeros(9))
role_of_row = active.role.to_numpy()
hist_A, hist_S, role_A, role_S = (np.zeros((len(rows), 9)) for _ in range(4))
for _, day in games.groupby("day", sort=True):
    for g in day.match_id:
        for i in rows_of_game.get(g, []):
            _, t, p, _ = rows[i]
            hist_A[i], hist_S[i] = A_p[t, p], S_p[t, p]
            role_A[i], role_S[i] = A_r[role_of_row[i]], S_r[role_of_row[i]]
    for g in day.match_id:
        ev = by_game[g]
        for (t, p, role), h in ev.groupby(["team_id", "player_id", "actor_role"]):
            na = np.bincount(h.zone, minlength=9).astype(float)
            ns = np.bincount(h.zone, weights=h.shot, minlength=9)
            A_p[t, p] = A_p[t, p] + na
            S_p[t, p] = S_p[t, p] + ns
            A_r[role] = A_r[role] + na
            S_r[role] = S_r[role] + ns
role_rate = (role_S + 0.01) / (role_A + 1.0)


def pois(lam, mask):
    return lam[mask] - y[mask] * np.log(lam[mask])


def fitted(rate):
    base = team_n * share * rate
    alpha = y[cal].sum() / base[cal].sum()
    return alpha * base


def choose(grid, make):
    return min(grid, key=lambda k: pois(fitted(make(k)), cal).sum())


def zone_rate(p_zone, kappa):
    s = (hist_S + kappa * role_rate) / (hist_A + kappa)
    return (p_zone * s).sum(1)


kappa = choose((5, 20, 50, 100, 200, 500, 1000), lambda k: zone_rate(p_pre, k))
r_pre, r_live = zone_rate(p_pre, kappa), zone_rate(p_live, kappa)
k_shots = choose((5, 20, 50, 100, 200, 500, 1000, 5000), lambda k: (prefix_sh + k * r_pre) / (prefix_n + k))
k_both = choose((5, 20, 50, 100, 200, 500, 1000, 5000), lambda k: (prefix_sh + k * r_live) / (prefix_n + k))
lam = dict(
    zones_pre=fitted(r_pre),
    zones_live=fitted(r_live),
    shots_live=fitted((prefix_sh + k_shots * r_pre) / (prefix_n + k_shots)),
    zones_shots=fitted((prefix_sh + k_both * r_live) / (prefix_n + k_both)),
)
pois_rows = {k: v - y * np.log(v) for k, v in lam.items()}
bern_rows = {k: -(np.where(y > 0, np.log1p(-np.exp(-v)), -v)) for k, v in lam.items()}

games_s, gidx = np.unique(active.game[score], return_inverse=True)
W = np.random.default_rng(20261202).multinomial(len(games_s), np.full(len(games_s), 1 / len(games_s)), size=5000)
nrow = np.bincount(gidx, minlength=len(games_s)).astype(float)


def gain(rows_loss, old, new):
    num = np.bincount(gidx, weights=(rows_loss[old] - rows_loss[new])[score], minlength=len(games_s))
    s = (W @ num) / (W @ nrow)
    return dict(gain_per_player_window=float(num.sum() / nrow.sum()),
                ci95=np.quantile(s, [0.025, 0.975]).round(6).tolist())


pairs = [("zones_pre", "zones_live"), ("zones_pre", "shots_live"), ("shots_live", "zones_shots"),
         ("zones_live", "zones_shots")]
report = dict(
    note=__doc__,
    settings=dict(kappa=kappa, k_shots=k_shots, k_both=k_both),
    sample=dict(player_windows=int(score.sum()), shots=int(y[score].sum()),
                windows_with_shot=int((y[score] > 0).sum()), prefix_shots=int(prefix_sh[score].sum())),
    poisson_nll_per_player_window={k: float(v[score].mean()) for k, v in pois_rows.items()},
    bernoulli_logloss_per_player_window={k: float(v[score].mean()) for k, v in bern_rows.items()},
    poisson_gains={f"{n}_over_{o}": gain(pois_rows, o, n) for o, n in pairs},
    bernoulli_gains={f"{n}_over_{o}": gain(bern_rows, o, n) for o, n in pairs},
)
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

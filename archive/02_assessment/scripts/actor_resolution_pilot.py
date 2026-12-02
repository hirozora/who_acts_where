"""Downstream task: who performed an observed event, given its team, time and location?

This is the "entity resolution" step of event generators (ScoutGPT resolves the player by
a rule) and the core of actor-attribution checks in data quality control.
Same England_train panel as window_roles.py / window_joint.py (88 / 111 / 67 matches;
cuts 15 and 30 of the first half; prefix = previous 15 minutes with a 2 s embargo).
Every qualifying action of the team in the next 15 minutes whose actor is an active named
player is resolved among the team's active named players.

Resolvers
  table_pre    p(i | zone) proportional to share_i * p_pre(zone | i)    (pre-match table)
  table_live   same with in-match shares and the review's in-match zone update (self_only)
  rule_pre     nearest pre-match mean location (x, y) to the event's exact (x, y):
               ScoutGPT-style rule using the player's history on earlier days
  rule_live    nearest mean location of the player's prefix actions; players without prefix
               actions use their pre-match mean
Players with no earlier-day actions take their club x static-role mean location (part of the
rule's definition). The rules see exact coordinates; the tables see only the 3x3 zone.
Two candidate sets: all active named players, or only those with the actor's static role
(ScoutGPT generates the role first). Metrics: top-1 accuracy for all resolvers (ties for
the tables broken toward the lowest candidate index, ties for the rules impossible in
practice) and per-action NLL for the tables.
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


def actor_prob(rate):
    return (1 - po[gi]) * rate / np.bincount(gi, weights=rate, minlength=ng)[gi]


def actor_loss(rate):
    return -np.dot(counts[cal], np.log(actor_prob(rate)[cal]))


s_pre = min((20, 45, 90, 180, 360, 720), key=lambda s: actor_loss((c + s * rr) / (m + s)))
rp = (c + s_pre * rr) / (m + s_pre)
s_live = min((5, 10, 20, 40, 80, 160, 320), key=lambda s: actor_loss((prefix_n + s * rp) / (recent_exp + s)))
share_pre = actor_prob(rp)
share_live = actor_prob((prefix_n + s_live * rp) / (recent_exp + s_live))
q_pre = share_pre[:, None] * zone_models["personal_pregame"][act]
q_live = share_live[:, None] * zone_models["self_only"][act]

acts = pd.read_parquet(args.data / "actions.parquet",
                       columns=["match_id", "kickoff", "period", "event_sec", "team_id", "player_id",
                                "actor_role", "zone", "x", "y"])
# pre-match mean locations on strictly earlier days (both halves), per player and club x role
games = acts[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"])
games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
by_game = {g: d for g, d in acts.groupby("match_id")}
rows_of_game = defaultdict(list)
for i, g in enumerate(active.game):
    rows_of_game[g].append(i)
sum_p, n_p = defaultdict(lambda: np.zeros(2)), defaultdict(float)
sum_cr, n_cr = defaultdict(lambda: np.zeros(2)), defaultdict(float)
pre_mean = np.full((len(active), 2), np.nan)
for _, day in games.groupby("day", sort=True):
    for g in day.match_id:
        for i in rows_of_game.get(g, []):
            t, p, role = active.team[i], active.player[i], active.role[i]
            if n_p[t, p] > 0:
                pre_mean[i] = sum_p[t, p] / n_p[t, p]
            else:
                assert n_cr[t, role] > 0, (t, role)
                pre_mean[i] = sum_cr[t, role] / n_cr[t, role]
    for g in day.match_id:
        ev = by_game[g]
        for (t, p, role), h in ev.groupby(["team_id", "player_id", "actor_role"]):
            xy = h[["x", "y"]].to_numpy(float)
            sum_p[t, p] = sum_p[t, p] + xy.sum(0)
            n_p[t, p] += len(h)
            sum_cr[t, role] = sum_cr[t, role] + xy.sum(0)
            n_cr[t, role] += len(h)

h1 = acts[acts.period == "1H"]
live_mean = pre_mean.copy()
for cut in (15, 30):
    sec = 60 * cut
    pre = h1[(h1.event_sec >= sec - 900) & (h1.event_sec < sec - 2)]
    means = pre.groupby(["match_id", "team_id", "player_id"])[["x", "y"]].mean()
    for i in np.flatnonzero(active.cut.eq(cut).to_numpy()):
        k = (active.game[i], active.team[i], active.player[i])
        if k in means.index:
            live_mean[i] = means.loc[k].to_numpy(float)

score_groups = query.index[query.merge(active[keys + ["block"]].drop_duplicates(), on=keys).block.eq("score")]
rows_by_group = defaultdict(list)
for i, g in enumerate(gi):
    rows_by_group[g].append(i)
records = []
for g in score_groups:
    game, team, cut = query.loc[g, keys]
    idx = np.array(rows_by_group[g])
    players = active.player.to_numpy()[idx]
    roles = active.role.to_numpy()[idx]
    sec = 60 * cut
    fut = h1[(h1.match_id == game) & (h1.team_id == team) & (h1.event_sec >= sec) & (h1.event_sec < sec + 900)]
    for e in fut.itertuples(index=False):
        hit = np.flatnonzero(players == e.player_id)
        if len(hit) == 0:
            continue
        true = hit[0]
        for scope in ("all", "role"):
            cand = np.arange(len(idx)) if scope == "all" else np.flatnonzero(roles == roles[true])
            out = dict(game=game, scope=scope, n_cand=len(cand))
            for name, q in (("table_pre", q_pre), ("table_live", q_live)):
                w = q[idx[cand], e.zone]
                p = w / w.sum()
                out[name + "_top1"] = float(cand[np.argmax(p)] == true)
                out[name + "_nll"] = float(-np.log(p[cand == true][0]))
            xy = np.array([e.x, e.y], float)
            for name, loc in (("rule_pre", pre_mean), ("rule_live", live_mean)):
                d = np.linalg.norm(loc[idx[cand]] - xy, axis=1)
                out[name + "_top1"] = float(cand[np.argmin(d)] == true)
            records.append(out)

df = pd.DataFrame(records)
report = dict(note=__doc__, settings=dict(pre_minutes=s_pre, live_pseudo=s_live))
rng = np.random.default_rng(20261202)
for scope, d in df.groupby("scope"):
    games_s, gidx = np.unique(d.game, return_inverse=True)
    W = rng.multinomial(len(games_s), np.full(len(games_s), 1 / len(games_s)), size=3000)
    nrow = np.bincount(gidx, minlength=len(games_s)).astype(float)

    def diff(col_new, col_old, sign=1.0):
        v = sign * (d[col_new].to_numpy() - d[col_old].to_numpy())
        num = np.bincount(gidx, weights=v, minlength=len(games_s))
        s = (W @ num) / (W @ nrow)
        return dict(diff=float(num.sum() / nrow.sum()), ci95=np.quantile(s, [0.025, 0.975]).round(5).tolist())

    report[scope] = dict(
        actions=len(d), mean_candidates=float(d.n_cand.mean()),
        top1={k: float(d[k + "_top1"].mean()) for k in ("table_pre", "table_live", "rule_pre", "rule_live")},
        nll={k: float(d[k + "_nll"].mean()) for k in ("table_pre", "table_live")},
        differences=dict(
            top1_table_live_minus_table_pre=diff("table_live_top1", "table_pre_top1"),
            top1_table_live_minus_rule_pre=diff("table_live_top1", "rule_pre_top1"),
            top1_table_live_minus_rule_live=diff("table_live_top1", "rule_live_top1"),
            nll_gain_table_live_over_pre=diff("table_live_nll", "table_pre_nll", sign=-1.0),
        ),
    )
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

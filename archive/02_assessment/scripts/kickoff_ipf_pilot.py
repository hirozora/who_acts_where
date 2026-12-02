"""Pilot 3: at kick-off, does line-up composition (via team-level zone margins) help?

For each team-match in the scoring block, forecast each STARTING outfield player's
first-half zone distribution (given he is the actor) at kick-off, with no in-match evidence.
  pre     : own pre-match profile (pseudo 20 to club x role prior)
  ipf     : seed q[i,z] = r_i * pre_i(z); rescale rows/columns (IPF) so that row sums equal
            r (player share from his historical actions per match, normalized over the XI)
            and column sums equal the team's historical zone distribution (earlier days only).
            The conditional q(z|i) then reflects competition for zones inside today's XI.
  ipf_a   : geometric blend pre^(1-a) * ipf^a, a fitted on calibration.
  side    : oracle tilt toward today's dominant lane measured on the SECOND half only
            (not available at kick-off; stands in for a team sheet), 2 params fitted on cal.
Target: 1st-half actions (0-45 min) of starters who play the whole first half.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--n-games", type=int, required=True)
parser.add_argument("--warmup", type=int, default=88)
parser.add_argument("--score-from", type=int, default=199)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()


def norm(x):
    return x / x.sum(-1, keepdims=True)


a = pd.read_parquet(args.data / "actions.parquet",
                    columns=["match_id", "kickoff", "period", "event_sec", "team_id", "player_id", "actor_role", "zone"])
assert a.match_id.nunique() == args.n_games
r = pd.read_parquet(args.data / "onpitch.parquet")
games = a[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"]).reset_index(drop=True)
games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
games["order"] = np.arange(len(games))
by_game = {g: d for g, d in a.groupby("match_id")}
ros = {g: d for g, d in r.groupby("match_id")}

hist = defaultdict(lambda: np.zeros(9))
apps = defaultdict(float)
club_role = defaultdict(lambda: np.zeros(9))
league_role = defaultdict(lambda: np.zeros(9))
team_zone = defaultdict(lambda: np.zeros(9))
recs = []
for _, day in games.groupby("day", sort=True):
    updates = []
    for g in day.itertuples():
        ev, ro = by_game[g.match_id], ros[g.match_id]
        for (t, p, role), h in ev.groupby(["team_id", "player_id", "actor_role"]):
            updates.append((t, p, role, np.bincount(h.zone, minlength=9).astype(float)))
        if g.order >= args.warmup:
            block = "score" if g.order >= args.score_from else "cal"
            for t, xi in ro[(ro.start == 0) & (ro.role != "GK")].groupby("team_id"):
                xi = xi[(xi.sub_end >= 45) & (xi.card_period != 0)]
                if len(xi) < 8 or team_zone[t].sum() == 0:
                    continue
                pre, rate = [], []
                for v in xi.itertuples():
                    lr = norm(league_role[v.role] + 1.0)
                    cr = norm(club_role[t, v.role] + 60.0 * lr)
                    pre.append(norm(hist[t, v.player_id] + 20.0 * cr))
                    rr = (hist[t, v.player_id].sum() + 40.0 * 1.0) / (apps[t, v.player_id] + 1.0)
                    rate.append(rr)
                pre, rate = np.array(pre), np.array(rate)
                share = rate / rate.sum()
                col = norm(team_zone[t] + 1.0)
                q = share[:, None] * pre
                for _ in range(200):
                    q *= (share / q.sum(1))[:, None]
                    q *= (col / q.sum(0))[None, :]
                ipf = norm(q)
                h1 = ev[(ev.team_id == t) & (ev.period == "1H")]
                h2 = ev[(ev.team_id == t) & (ev.period == "2H")]
                for k, v in enumerate(xi.itertuples()):
                    y = np.bincount(h1[h1.player_id == v.player_id].zone, minlength=9).astype(float)
                    lane2 = np.bincount(h2[h2.player_id == v.player_id].zone % 3, minlength=3).astype(float)
                    recs.append(dict(game=g.match_id, block=block, y=y, pre=pre[k], ipf=ipf[k], lane2=lane2))
    for t, p, role, c in updates:
        hist[t, p] += c
        apps[t, p] += 1.0
        club_role[t, role] += c
        league_role[role] += c
        team_zone[t] += c

df = pd.DataFrame(recs)
Y, PRE, IPF, L2 = np.stack(df.y), np.stack(df.pre), np.stack(df.ipf), np.stack(df.lane2)
cal = (df.block == "cal").to_numpy()
score = ~cal
lz = np.arange(9) % 3


def L(P):
    return -(Y * np.log(P)).sum(1)


alpha = min(np.linspace(0, 1, 21), key=lambda al: L(norm(PRE ** (1 - al) * IPF ** al))[cal].sum())
BL = norm(PRE ** (1 - alpha) * IPF ** alpha)
pre_dom = np.stack([PRE[:, lz == j].sum(1) for j in range(3)], 1).argmax(1)
has = L2.sum(1) >= 5
side = np.where(has, L2.argmax(1), -1)
diff = has & (side != pre_dom)


def tilt(th):
    on = (lz[None, :] == side[:, None]) & has[:, None]
    return norm(PRE * np.where(on, np.exp(np.where(diff, th[1], th[0]))[:, None], 1.0))


fit = minimize(lambda th: L(tilt(th))[cal].sum(), [0.3, 0.7], method="Nelder-Mead")
SIDE = tilt(fit.x)
models = dict(pre=PRE, ipf=IPF, ipf_blend=BL, side_oracle=SIDE)
games_s, gidx = np.unique(df.game[score], return_inverse=True)
boot = np.random.default_rng(11).multinomial(len(games_s), np.full(len(games_s), 1 / len(games_s)), size=3000)
den = np.bincount(gidx, weights=Y[score].sum(1), minlength=len(games_s))
res = dict(note=__doc__, alpha=float(alpha), side_theta=fit.x.tolist(), player_halves=int(score.sum()),
           actions=int(Y[score].sum()), nll={k: float(L(P)[score].sum() / Y[score].sum()) for k, P in models.items()})
for new in ("ipf", "ipf_blend", "side_oracle"):
    num = np.bincount(gidx, weights=(L(PRE) - L(models[new]))[score], minlength=len(games_s))
    s = (boot @ num) / (boot @ den)
    res[f"{new}_over_pre"] = dict(gain=float(num.sum() / den.sum()), ci95=np.quantile(s, [0.025, 0.975]).round(4).tolist())
args.out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))

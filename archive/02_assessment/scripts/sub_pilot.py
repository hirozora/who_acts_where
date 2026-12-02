"""Pilot: where does a substitute act in his first 15 minutes?

Target: the incoming player's 3x3 start-zone distribution (given he is the actor) over
[t0, t0 + 15 min), t0 = (sub minute + 1) * 60 s of match time (2nd half = 2700 s + period clock).
Matches ordered by kick-off; same split as the review: first 88 build profiles only,
next 111 = calibration (fit 1-2 weights), last 67 = scoring. Pre-match profiles use strictly
earlier match days only (both halves), shrunk to the club x static-role prior.

Predictors for the incoming player's conditional zone distribution:
  own      : incoming player's own pre-match profile
  out_pre  : the replaced player's pre-match profile (slot prior)
  out_live : the replaced player's in-match counts up to t0, shrunk to out_pre
  mix      : w * own + (1 - w) * out_live, w fitted on calibration, separately for
             same static role vs different static role
  live_k   : the incoming player's own update after observing his first k actions is NOT
             used here (pure cold start at t0).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--matches", type=Path, required=True)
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
a["t"] = np.where(a.period == "2H", 2700.0 + a.event_sec, np.minimum(a.event_sec, 2700.0))
roster = pd.read_parquet(args.data / "onpitch.parquet", columns=["match_id", "team_id", "player_id", "role"])
role_of = {(m, t, p): r for m, t, p, r in roster.itertuples(index=False)}
raw = {m["wyId"]: m for m in json.load(open(args.matches))}

games = a[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"]).reset_index(drop=True)
games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
games["order"] = np.arange(len(games))
by_game = {g: d for g, d in a.groupby("match_id")}

hist = defaultdict(lambda: np.zeros(9))        # (team, player) -> counts over earlier days
club_role = defaultdict(lambda: np.zeros(9))   # (team, role)
league_role = defaultdict(lambda: np.zeros(9)) # role
B = 20.0
rows = []
for _, day in games.groupby("day", sort=True):
    updates = []
    for g in day.itertuples():
        ev = by_game[g.match_id]
        for (t, p, role), h in ev.groupby(["team_id", "player_id", "actor_role"]):
            updates.append((t, p, role, np.bincount(h.zone, minlength=9).astype(float)))
        if g.order < args.warmup:
            continue
        block = "score" if g.order >= args.score_from else "cal"

        def profile(t, p, role):
            lr = norm(league_role[role] + 1.0)
            cr = norm(club_role[t, role] + 60.0 * lr)
            return norm(hist[t, p] + B * cr), hist[t, p].sum()

        for tid, td in raw[g.match_id]["teamsData"].items():
            t = int(tid)
            subs = td["formation"].get("substitutions")
            for s in (subs if isinstance(subs, list) else []):
                pin, pout, minute = s["playerIn"], s["playerOut"], s["minute"]
                if not (46 <= minute <= 85):
                    continue
                t0 = (minute + 1) * 60.0
                window = ev[(ev.team_id == t) & (ev.t >= t0) & (ev.t < t0 + 900)]
                y = np.bincount(window[window.player_id == pin].zone, minlength=9).astype(float)
                if y.sum() == 0:
                    continue
                r_in = role_of[g.match_id, t, pin]
                r_out = role_of[g.match_id, t, pout]
                own, n_own = profile(t, pin, r_in)
                out_pre, _ = profile(t, pout, r_out)
                live_out = np.bincount(ev[(ev.team_id == t) & (ev.player_id == pout) & (ev.t < t0)].zone,
                                       minlength=9).astype(float)
                rows.append(dict(game=g.match_id, order=g.order, block=block, team=t, minute=minute,
                                 same_role=r_in == r_out, n_own_hist=n_own, n_out_live=live_out.sum(),
                                 y=y, own=own, out_pre=out_pre, live_out=live_out))
    for t, p, role, c in updates:
        hist[t, p] += c
        club_role[t, role] += c
        league_role[role] += c

df = pd.DataFrame(rows)
Y = np.stack(df.y)
OWN, OUTP, LIVE = np.stack(df.own), np.stack(df.out_pre), np.stack(df.live_out)
cal = (df.block == "cal").to_numpy()
score = ~cal
same = df.same_role.to_numpy()


def nll(P, mask):
    return float(-(Y[mask] * np.log(P[mask])).sum() / Y[mask].sum())


def loss_rows(P):
    return -(Y * np.log(P)).sum(1)


k_grid = (2, 5, 10, 20, 40, 80)
best_k = min(k_grid, key=lambda k: loss_rows(norm(LIVE + k * OUTP))[cal].sum())
OUTL = norm(LIVE + best_k * OUTP)
w_grid = np.linspace(0, 1, 21)
w = {}
for flag in (True, False):
    m = cal & (same == flag)
    w[flag] = float(min(w_grid, key=lambda v: loss_rows(v * OWN + (1 - v) * OUTL)[m].sum()))
W = np.where(same, w[True], w[False])[:, None]
MIX = W * OWN + (1 - W) * OUTL
models = dict(own=OWN, out_pre=OUTP, out_live=OUTL, mix=MIX)

games_s, gidx = np.unique(df.game[score], return_inverse=True)
boot = np.random.default_rng(20261202).multinomial(len(games_s), np.full(len(games_s), 1 / len(games_s)), size=5000)


def paired(old, new, mask):
    d = loss_rows(models[old]) - loss_rows(models[new])
    sel = score & mask
    gi = gidx[sel[score]]
    num = np.bincount(gi, weights=d[sel], minlength=len(games_s))
    den = np.bincount(gi, weights=Y[sel].sum(1), minlength=len(games_s))
    s = (boot @ num) / (boot @ den)
    return dict(gain=float(num.sum() / den.sum()), ci95=np.quantile(s, [0.025, 0.975]).round(4).tolist())


report = dict(note=__doc__, settings=dict(out_live_k=best_k, w_same_role=w[True], w_diff_role=w[False]),
              counts=dict(subs_cal=int(cal.sum()), subs_score=int(score.sum()),
                          actions_score=int(Y[score].sum()), same_role_share_score=float(same[score].mean())))
for name, mask in dict(all=np.ones(len(df), bool), same_role=same, diff_role=~same).items():
    sel = score & mask
    report[name] = dict(subs=int(sel.sum()), actions=int(Y[sel].sum()),
                        nll={k: nll(P, sel) for k, P in models.items()},
                        gains={f"{new}_over_{old}": paired(old, new, mask) for old, new in
                               [("own", "out_live"), ("own", "mix"), ("out_live", "mix"), ("out_pre", "out_live")]})
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

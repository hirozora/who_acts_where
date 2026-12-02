"""Pilot 2: after a substitution, do continuing teammates change where they act?

For every substitution (minute 46-85) in a scoring-block match, compare each CONTINUING
outfield teammate's zone distribution in the 15 minutes after t0 with what his own in-match
history up to t0 predicts. Contrast with matched NON-substitution control windows of the
same team (same match, query times without any substitution of that team in
[q - 15 min, q + 15 min)), so that the effect of a substitution is separated from ordinary
drift of in-match profiles.

Predictor (same family as the review): pre-match profile (pseudo 20 to club x role prior)
updated with the player's own in-match counts since kick-off (pseudo B, chosen on calibration).
Report the per-action NLL of continuing teammates in post-substitution windows vs control
windows, split by whether the substitution changed the static role (DF/MD/FW) of the slot.
If the in-match model degrades much more after role-changing substitutions, teammates are
reorganizing and a relational/re-assignment model has something to learn.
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

hist = defaultdict(lambda: np.zeros(9))
club_role = defaultdict(lambda: np.zeros(9))
league_role = defaultdict(lambda: np.zeros(9))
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
        for tid, td in raw[g.match_id]["teamsData"].items():
            t = int(tid)
            subs = td["formation"].get("substitutions")
            subs = [s for s in (subs if isinstance(subs, list) else []) if isinstance(s, dict)]
            sub_times = [(s["minute"] + 1) * 60.0 for s in subs]
            involved = {s["playerIn"] for s in subs} | {s["playerOut"] for s in subs}
            queries = [((s["minute"] + 1) * 60.0, "sub", role_of[g.match_id, t, s["playerIn"]]
                        != role_of[g.match_id, t, s["playerOut"]])
                       for s in subs if 46 <= s["minute"] <= 85]
            # control query times every 5 minutes in the 2nd half, no sub within +-15 min
            for q in np.arange(2700 + 60 * 1, 2700 + 60 * 41, 300.0):
                if all(abs(q - st) >= 900 for st in sub_times):
                    queries.append((q, "control", False))
            team_ev = ev[ev.team_id == t]
            for q, kind, role_change in queries:
                before = team_ev[team_ev.t < q]
                after = team_ev[(team_ev.t >= q) & (team_ev.t < q + 900)]
                # continuing players: acted before q and after q, never substituted in this match
                cont = set(before.player_id) & set(after.player_id)
                actor_role = dict(zip(team_ev.player_id, team_ev.actor_role))
                cont = [p for p in cont if p not in involved and actor_role[p] != "GK"]
                for p in cont:
                    role = actor_role[p]
                    lr = norm(league_role[role] + 1.0)
                    cr = norm(club_role[t, role] + 60.0 * lr)
                    pre = norm(hist[t, p] + 20.0 * cr)
                    live = np.bincount(before[before.player_id == p].zone, minlength=9).astype(float)
                    y = np.bincount(after[after.player_id == p].zone, minlength=9).astype(float)
                    rows.append(dict(game=g.match_id, block=block, team=t, q=q, kind=kind,
                                     role_change=role_change, pre=pre, live=live, y=y))
    for t, p, role, c in updates:
        hist[t, p] += c
        club_role[t, role] += c
        league_role[role] += c

df = pd.DataFrame(rows)
Y, PRE, LIVE = np.stack(df.y), np.stack(df.pre), np.stack(df.live)
cal = (df.block == "cal").to_numpy()
score = ~cal


def loss_rows(P):
    return -(Y * np.log(P)).sum(1)


best_b = min((5, 10, 20, 40, 80), key=lambda b: loss_rows(norm(b * PRE + LIVE))[cal & (df.kind == "control").to_numpy()].sum())
UPD = norm(best_b * PRE + LIVE)
L_pre, L_upd = loss_rows(PRE), loss_rows(UPD)

res = dict(note=__doc__, pseudo=best_b)
groups = dict(control=(df.kind == "control").to_numpy(),
              sub_same_role=((df.kind == "sub") & ~df.role_change).to_numpy(),
              sub_role_change=((df.kind == "sub") & df.role_change).to_numpy())
games_s, gidx = np.unique(df.game[score], return_inverse=True)
boot = np.random.default_rng(7).multinomial(len(games_s), np.full(len(games_s), 1 / len(games_s)), size=3000)
for name, m in groups.items():
    sel = score & m
    gi = gidx[sel[score]]
    den = np.bincount(gi, weights=Y[sel].sum(1), minlength=len(games_s))
    gain = np.bincount(gi, weights=(L_pre - L_upd)[sel], minlength=len(games_s))
    s = (boot @ gain) / np.maximum(boot @ den, 1e-9)
    res[name] = dict(player_windows=int(sel.sum()), actions=int(Y[sel].sum()),
                     nll_pre=float(L_pre[sel].sum() / Y[sel].sum()),
                     nll_inmatch=float(L_upd[sel].sum() / Y[sel].sum()),
                     inmatch_gain=float(gain.sum() / den.sum()),
                     inmatch_gain_ci95=np.quantile(s, [0.025, 0.975]).round(4).tolist())
args.out.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))

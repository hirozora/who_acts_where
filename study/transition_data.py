"""Fixtures, strictly previous-day profiles, and event clocks used by D6–D9."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
LEAGUES = {"wy": ["eng", "fra", "ger", "ita", "esp"], "sb": ["eng", "fra", "ita", "esp"]}
DEV_LEAGUES = {"wy": ["eng", "fra", "ger"], "sb": ["eng"]}
LAG = 2.
EPS = 1e-6


def norm(x):
    return x / np.sum(x, axis=-1, keepdims=True)


def counts(z):
    return np.bincount(z, minlength=9).astype(float)


class Profiles:
    """All primary actions on earlier match dates; update only after finishing each day."""

    def __init__(self):
        self.personal = defaultdict(lambda: np.zeros(9))
        self.club_role = defaultdict(lambda: np.zeros(9))
        self.role = defaultdict(lambda: np.zeros(9))
        self.team = defaultdict(lambda: np.zeros(9))
        self.minutes = defaultdict(float)
        self.role_minutes = defaultdict(float)
        self.shifts = defaultdict(lambda: np.zeros(9))

    def player(self, t, p, r):
        population = norm(self.role[r] + 1.)
        club = norm(self.club_role[t, r] + 30. * population)
        return norm(self.personal[t, p] + 30. * club)

    def rate(self, t, p, r):
        club_rate = (self.club_role[t, r].sum() + 30.) / (self.role_minutes[t, r] + 90.)
        return (self.personal[t, p].sum() + 90.*club_rate) / (self.minutes[t, p] + 90.)

    def update(self, g):
        for row in g.roster.itertuples():
            exposure = max(0., min(row.stop, g.end)-min(row.start, g.end)) / 60.
            self.minutes[row.team_id, row.player_id] += exposure
            self.role_minutes[row.team_id, row.role] += exposure
        for (t, p), (ts, zs) in g.by_player.items():
            role = g.roles.get((t, p), "UNK")
            n = counts(zs)
            self.personal[t, p] += n
            self.club_role[t, role] += n
            self.role[role] += n
            self.team[t] += n
            # Only use fine positions that had actually been announced at an event.
            entries = g.position_history.get((t, p), [])
            if entries:
                st = np.asarray([row[0] for row in entries])
                ps = np.asarray([row[1] for row in entries])
                j = np.searchsorted(st, ts - LAG, side="left") - 1
                for pos in np.unique(ps):
                    mask = (j >= 0) & (ps[j] == pos)
                    self.shifts[pos] += counts(zs[mask])


class Game:
    def __init__(self, fx, tables):
        self.fx = fx
        halves = tables["halves"]
        self.half_end = max(2700., float(halves.loc[halves.period == 1, "end_sec"].iloc[0]))
        self.end = self.half_end + float(halves.loc[halves.period == 2, "end_sec"].iloc[0])
        self.teams = (int(fx.home_id), int(fx.away_id))
        self.roster = tables["roster"].copy()
        self.roster["start"] = self.clock(self.roster.start_period, self.roster.start_sec)
        self.roster["stop"] = self.clock(self.roster.end_period, self.roster.end_sec)
        self.roles = {(s.team_id, s.player_id): s.role for s in self.roster.itertuples()}
        self.position_history = defaultdict(list)
        pos = tables["positions"].copy()
        pos["t"] = self.clock(pos.period, pos.sec)
        self.position_changes = []
        for r in pos.sort_values(["t", "player_id"], kind="stable").itertuples():
            history = self.position_history[r.team_id, r.player_id]
            if r.reason == "shift" and r.period == 2:
                old = history[-1][1] if history else 0
                if old and r.position and old != r.position:
                    self.position_changes.append((r.team_id, r.player_id, r.t, old, r.position))
            history.append((r.t, r.position))
        # Substitution notices identify the replaced slot. In particular, they do not
        # identify an entrant's fine position. Only published snapshots enter features.
        self.subs = tables["subs"].copy()
        self.subs["t"] = self.clock(self.subs.period, self.subs.sec)
        self.reds = tables["reds"].copy()
        self.reds["t"] = self.clock(self.reds.period, self.reds.sec)
        self.goals = tables["goals"].copy()
        self.goals["t"] = self.clock(self.goals.period, self.goals.sec)
        a = tables["actions"]
        a = a.loc[a.primary.astype(bool), ["team_id", "player_id", "period", "sec", "seq", "z"]].copy()
        a["t"] = self.clock(a.period, a.sec)
        a.sort_values(["t", "seq"], inplace=True, kind="stable")
        self.by_player = {(t, p): (h.t.to_numpy(), h.z.to_numpy(np.int64))
                          for (t, p), h in a.groupby(["team_id", "player_id"], sort=False)}
        self.empty_actions = (np.zeros(0), np.zeros(0, dtype=np.int64))

    def clock(self, period, sec):
        # Preserve 1H stoppage time when an assessment crosses the break. (3,0) denotes full time.
        return np.where(period == 1, sec, np.where(period == 2, self.half_end + sec, np.inf))

    def actions(self, t, p):
        return self.by_player.get((t, p), self.empty_actions)

    def hist(self, t, p, q, start=-np.inf):
        ts, zs = self.actions(t, p)
        i, j = np.searchsorted(ts, [start, q - LAG], side="left")
        return counts(zs[i:j])

    def after(self, t, p, q, end):
        ts, zs = self.actions(t, p)
        i, j = np.searchsorted(ts, [q, end], side="left")
        return ts[i:j], zs[i:j]

    def active(self, t, q):
        r = self.roster
        return r.loc[(r.team_id == t) & (r.start <= q) & (r.stop > q), "player_id"].tolist()

    def position(self, t, p, cutoff):
        avail = [v for s, v in self.position_history.get((t, p), []) if s < cutoff]
        return avail[-1] if avail else 0


def league_games(provider, league, phase):
    path = DATA / f"{provider}_{league}"
    games = pd.read_parquet(path / "fixtures.parquet").sort_values(["date", "match_id"])
    if phase == "develop":
        games = games[games.split.isin(["warmup", "cal", "dev"])]
    ids = games.match_id.astype(int).tolist()
    tables = {}
    for name in ["actions", "roster", "subs", "reds", "goals", "halves", "positions"]:
        data = pd.read_parquet(path / f"{name}.parquet", filters=[("match_id", "in", ids)])
        tables[name] = (data.iloc[:0], {k: h for k, h in data.groupby("match_id", sort=False)})
    profile = Profiles()
    day = pd.to_datetime(games.date, utc=True).dt.date
    for _, fixtures in games.groupby(day, sort=True):
        played = []
        for fx in fixtures.itertuples():
            g = Game(fx, {n: entries.get(fx.match_id, empty) for n, (empty, entries) in tables.items()})
            if fx.split in ({"dev", "cal"} if phase == "develop" else {"confirm"}):
                yield g, profile
            played.append(g)
        for g in played:
            profile.update(g)

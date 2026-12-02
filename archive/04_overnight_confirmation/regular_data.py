"""Chronological inputs and targets for 15-minute team on-ball forecasts."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd


CUTS = (15, 30, 60, 75)
ZERO = np.zeros(9)


def norm(x):
    return x / x.sum(axis=-1, keepdims=True)


def read_games(folder, stop, mark, source):
    fixtures = pd.read_parquet(folder / 'fixtures.parquet', filters=[('date', '<', stop)])
    fixtures = fixtures.sort_values(['date', 'match_id'])
    if fixtures.empty or fixtures.match_id.duplicated().any():
        raise ValueError(f'Invalid or empty fixtures before {stop}')
    ids = fixtures.match_id.tolist()
    filters = [('match_id', 'in', ids)]
    act_filters = filters + ([('is_pass', '==', True)] if mark == 'pass' else [])
    def read(name, filt):
        frame = pd.read_parquet(folder / (name + '.parquet'), filters=filt)
        return {int(g): v for g, v in frame.groupby('match_id', sort=False)}, frame.iloc[:0]
    actions, no_actions = read('actions', act_filters)
    rosters, _ = read('roster', filters)
    positions, no_positions = read('positions', filters)
    halves, _ = read('halves', filters)
    for day, matches in fixtures.groupby('date', sort=True):
        games = []
        for mid in matches.match_id:
            roster = rosters[mid]
            if source == 'sb':
                roster = roster[['team_id','player_id','role','reg_start_t','reg_end_t']].rename(
                    columns={'reg_start_t':'start_t','reg_end_t':'end_t'})
            acts = actions.get(mid, no_actions)
            if not acts.z.between(0, 8).all():
                raise ValueError(f'Invalid zone in match {mid}')
            games.append((int(mid), acts, roster, positions.get(mid, no_positions), halves[mid]))
        yield str(day), games


def ninecounts(players, zones, eligible):
    # The last row pools actors unavailable at the cutoff.
    slots = pd.Index(eligible).get_indexer(players)
    slots[slots < 0] = len(eligible)
    return np.bincount(slots * 9 + zones, minlength=(len(eligible)+1)*9).reshape(-1,9)


def visible_roster(roster, cut):
    eligible = roster[(roster.start_t <= cut) & (roster.end_t > cut)].sort_values('player_id')
    if eligible.empty or eligible.player_id.duplicated().any() or (eligible.player_id == -1).any():
        raise ValueError('Invalid eligible roster')
    return eligible


def visible_positions(positions, minute):
    period = 1 if minute < 45 else 2
    return positions[(positions.period < period) | ((positions.period == period) & (positions.t < minute*60-2))]


def fine_positions(positions, players, minute, view):
    pos = visible_positions(positions[positions.source == view], minute)
    pos = pos.sort_values(['period','t','seq'],kind='stable').drop_duplicates('player_id',keep='last')
    return pos.set_index('player_id').position.reindex(players).to_numpy()


def inputs(acts, roster, positions, minute, view):
    sec = minute*60
    period = 1 if minute < 45 else 2
    eligible = visible_roster(roster, sec)
    seen = acts[(acts.period == period) & (acts.t >= sec-900) & (acts.t < sec-2)]
    players = eligible.player_id.to_numpy(dtype=int)
    recent = ninecounts(seen.player_id.to_numpy(), seen.z.to_numpy(dtype=int), players)[:-1]
    roles = eligible.role.fillna('UNK').to_numpy(dtype=str)
    fresh = np.maximum(0, sec-2 - np.maximum(sec-900, eligible.start_t.to_numpy())) / 60
    if view != 'coarse':
        fine = fine_positions(positions, players, minute, view)
    else:
        fine = np.full(len(players), None)
    return players, roles, fine, recent, fresh


@dataclass
class Window:
    match_id: int
    day: str
    team: int
    cut: int
    view: str
    ids: np.ndarray
    roles: np.ndarray
    prior: np.ndarray
    recent: np.ndarray
    histories: list
    actor: np.ndarray
    pre_actor: np.ndarray
    outside: np.ndarray
    target: np.ndarray
    fine_count: int
    common_fine: np.ndarray


class History:
    def __init__(self):
        self.counts = defaultdict(lambda: ZERO.copy())
        self.minutes = defaultdict(float)
        self.past_games = defaultdict(list)
        self.outcounts = defaultdict(lambda: np.zeros(10))

    def team_windows(self, mid, day, team, acts, roster, pos, halves, views, score, audit):
        updates = []
        for cut in CUTS:
            sec = cut*60
            period = 1 if cut < 45 else 2
            if period not in halves or halves[period] < sec+900:
                continue
            eligible = visible_roster(roster, sec)
            future = acts[(acts.period == period) & (acts.t >= sec) & (acts.t < sec+900)]
            target = ninecounts(future.player_id.to_numpy(), future.z.to_numpy(dtype=int), eligible.player_id)
            updates.append((cut, np.r_[target[-1], target.sum()]))
            if not score:
                continue
            common_fine = np.zeros(len(eligible),dtype=bool)
            if 'strict' in views and 'archive' in views:
                known = [pd.notna(fine_positions(pos, eligible.player_id, cut, v)) for v in ('strict','archive')]
                common_fine = known[0] & known[1]
            for view in views:
                data = inputs(acts, roster, pos, cut, view)
                ids, roles, fine, recent, exposure = data
                if audit:
                    stripped = roster[roster.start_t <= sec].copy()
                    stripped.loc[stripped.end_t > sec, 'end_t'] = sec+1
                    repeated = inputs(acts[(acts.period < period) | ((acts.period == period) & (acts.t < sec-2))],
                                      stripped, visible_positions(pos,cut) if view != 'coarse' else pos.iloc[:0], cut, view)
                    for k, (actual, truncated) in enumerate(zip(data, repeated)):
                        if k == 2:
                            actual = pd.Series(actual).fillna('__none__').tolist()
                            truncated = pd.Series(truncated).fillna('__none__').tolist()
                        np.testing.assert_array_equal(actual, truncated)
                priors, prematch, histories = [], [], []
                o = self.outcounts[cut]
                c = self.outcounts[team, cut]
                omass = (c[:9].sum() + 500*(o[:9].sum()+1)/(o[9]+2))/(c[9]+500)
                op = norm(c[:9] + 50*norm(o[:9]+1.))
                for i, role, position in zip(ids, roles, fine):
                    pkey, rkey, ckey = ('person',team,i), ('role',role), ('clubrole',team,role)
                    rp = norm(self.counts[rkey] + 1.)
                    cp = norm(self.counts[ckey] + 60*rp)
                    person = norm(self.counts[pkey] + 20*cp)
                    if pd.notna(position):
                        position = str(position)
                        fp = norm(self.counts['position',position] + 60*cp)
                        fc = norm(self.counts['clubpos',team,position] + 60*fp)
                        # The recorded position can update even an established player's usual side.
                        person = norm(self.counts['personpos',team,i,position] + 20*norm(np.sqrt(fc*person)))
                    priors.append(person)
                    rr = (self.counts[rkey].sum()+1)/(self.minutes[rkey]+2)
                    cr = (self.counts[ckey].sum()+180*rr)/(self.minutes[ckey]+180)
                    prematch.append((self.counts[pkey].sum()+180*cr)/(self.minutes[pkey]+180))
                    histories.append(self.past_games[team,i].copy())
                pre = np.asarray(prematch)
                rate = (recent.sum(1)+15*pre)/(exposure+15)
                yield Window(mid, day, team, cut, view, ids, roles, np.stack(priors), recent, histories,
                             norm(rate)*(1-omass), norm(pre)*(1-omass), omass*op,
                             target, int(pd.notna(fine).sum()), common_fine)
        return updates

    def advance(self, team, acts, roster, updates):
        for cut, v in updates:
            self.outcounts[cut] += v
            self.outcounts[team,cut] += v
        for row in roster.itertuples():
            exposure = max(0., min(5400.,row.end_t)-max(0.,row.start_t))/60
            for key in [('person',team,row.player_id),('role',row.role),('clubrole',team,row.role)]:
                self.minutes[key] += exposure
        # Use past completed regulation windows, excluding both periods' extra time.
        a = acts[((acts.period == 1) & (acts.t < 2700)) | ((acts.period == 2) & (acts.t >= 2700) & (acts.t < 5400))]
        for player, g in a.groupby('player_id',sort=False):
            z = np.bincount(g.z.to_numpy(dtype=int), minlength=9)
            self.counts['person',team,player] += z
            self.past_games[team,player].append(z.reshape(3,3).sum(0))
        for role, g in a.groupby('role',dropna=False,sort=False):
            z = np.bincount(g.z.to_numpy(dtype=int), minlength=9)
            self.counts['role',role] += z
            self.counts['clubrole',team,role] += z
        for (player,position), g in a.dropna(subset=['position']).groupby(['player_id','position'],sort=False):
            position = str(position)
            z = np.bincount(g.z.to_numpy(dtype=int), minlength=9)
            self.counts['personpos',team,player,position] += z
            self.counts['position',position] += z
            self.counts['clubpos',team,position] += z


def windows(folder, mark, start, stop, views, source, audit=False):
    history = History()
    for day, games in read_games(folder, stop, mark, source):
        updates = []
        for mid, actions, roster, positions, halves in games:
            ends = dict(zip(halves.period, halves.end_t))
            for team, r in roster.groupby('team_id',sort=True):
                a = actions[actions.team_id == team]
                p = positions[positions.team_id == team]
                iterator = history.team_windows(mid,day,team,a,r,p,ends,views,day >= start,audit)
                while True:
                    try:
                        w = next(iterator)
                    except StopIteration as done:
                        updates.append((team,a,r,done.value))
                        break
                    yield w
        # All fixtures played on one date precede this update, even with different kickoff times.
        for args in updates:
            history.advance(*args)

"""Construct substitution, announced tactical-change, and regular-clock forecasts."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ZERO = np.zeros(9)


def norm(x):
    return x / x.sum(axis=-1, keepdims=True)


def counts(z):
    return np.bincount(np.asarray(z, int), minlength=9).astype(float)


def js(p, q):
    m = (p + q) / 2
    return ((p * np.log(p / m)).sum() + (q * np.log(q / m)).sum()) / 2


def tables(data, stop):
    fx = pd.read_parquet(data / 'fixtures.parquet', filters=[('date', '<', stop)])
    fx['date'] = pd.to_datetime(fx.date).dt.strftime('%Y-%m-%d')
    fx = fx[fx.date < stop].sort_values(['date', 'match_id'])
    assert not fx.match_id.duplicated().any() and len(fx)
    ids = fx.match_id.tolist()
    frames = {}
    for name in ('actions', 'roster', 'positions', 'subs', 'halves'):
        df = pd.read_parquet(data / (name + '.parquet'), filters=[('match_id', 'in', ids)])
        frames[name] = dict(tuple(df.groupby('match_id', sort=False))), df.iloc[:0]
    return fx, frames


class History:
    def __init__(self):
        self.counter = defaultdict(lambda: np.zeros(9))

    def add(self, team, player, role, position, zones):
        c = self.counter
        for key in [('p', team, player), ('r', role), ('tr', team, role)]:
            c[key] += zones
        if pd.notna(position) and position:
            for key in [('f', position), ('tf', team, position), ('pf', team, player, position)]:
                c[key] += zones

    def prior(self, team, player, role, fine=None):
        c = self.counter
        coarse = norm(c['tr', team, role] + 60 * norm(c['r', role] + 1))
        own = norm(c['p', team, player] + 20 * coarse)
        if fine is None:
            return own
        fine_pop = norm(c['tf', team, fine] + 60 * norm(c['f', fine] + 1))
        return norm(c['pf', team, player, fine] + 20 * own + 20 * fine_pop)


def active(roster, t, *, period=None, seq=None):
    if seq is not None:
        return roster[(roster.start_seq <= seq) & (roster.end_seq > seq)]
    if period is not None:
        begun = (roster.start_period < period) | ((roster.start_period == period) & (roster.start_t <= t))
        ended = (roster.end_period < period) | ((roster.end_period == period) & (roster.end_t <= t))
        return roster[begun & ~ended]
    return roster[(roster.start_t <= t) & (roster.end_t > t)]


def fine_snapshot(pos, source, period, t, seq):
    p = pos[pos.source == source]
    if not p.empty:
        if source == 'strict':
            p = p[p.seq <= seq].sort_values('seq', kind='stable')
        else:
            previous = (p.period < period) if 'period' in p else False
            current = (p.period == period) if 'period' in p else True
            p = p[previous | (current & (p.t <= t))].sort_values(
                [k for k in ('period', 't', 'seq') if k in p], kind='stable')
    return dict(zip(p.player_id, p.position))


def team_subs(league, provider, team, day, mid, hist, ev, roster, pos, subs):
    rows = []
    roles = dict(zip(roster.player_id, roster.role))
    for s in subs.itertuples():
        if s.period != 2 or not (46 <= s.m <= 85):
            continue
        t = s.t
        if provider == 'sb':
            before = ev[ev.seq < s.seq]
            future = ev[(ev.seq > s.seq) & (ev.period == 2) & (ev.t >= t) & (ev.t < t + 900)]
            batch = subs[(subs.period == s.period) & (subs.t == t)]
            delivered = batch[batch.seq <= s.seq]
            eligible = active(roster, t, seq=s.seq)
            future = future.sort_values('seq', kind='stable')
        else:
            before = ev[(ev.period < 2) | (ev.t < t)]
            future = ev[(ev.period == 2) & (ev.t >= t) & (ev.t < t + 900)]
            batch = subs[subs.m == s.m]
            delivered = batch
            eligible = active(roster, t)
        exclude = set(delivered.entrant) | set(delivered.outgoing)
        peers = [r.player_id for r in eligible.itertuples()
                 if r.role == roles[s.outgoing] and r.player_id not in exclude]
        live = {p: counts(h.z) for p, h in before.groupby('player_id', sort=False)}
        fine = {v: fine_snapshot(pos, v, 2, t, s.seq) for v in ('strict', 'archive')} if provider == 'sb' else {}
        coverage = {v: ('both' if s.entrant in p and s.outgoing in p else
                         'out_only' if s.outgoing in p else 'in_only' if s.entrant in p else 'neither')
                    for v, p in fine.items()}
        zones = future.loc[future.player_id == s.entrant, 'z'].to_numpy(dtype=int)
        for view in (['coarse', 'strict', 'archive'] if provider == 'sb' else ['coarse']):
            positions = fine.get(view, {})
            prior = {p: hist.prior(team, p, roles[p], positions.get(p)) for p in [s.entrant, s.outgoing, *peers]}
            peer = min(peers, key=lambda p: (js(prior[p], prior[s.outgoing]), p)) if peers else None
            rows.append(dict(league=league, date=day, match_id=mid, team=team, entrant=s.entrant,
                             outgoing=s.outgoing, t=t, view=view, own=prior[s.entrant], out=prior[s.outgoing],
                             same_role=roles[s.entrant] == roles[s.outgoing], cold=s.entrant not in live, live=live.get(s.outgoing, ZERO),
                             peer_pre=prior[peer] if peer is not None else None,
                             peer_live=live.get(peer, ZERO) if peer is not None else None, zones=zones,
                             batch_size=len(batch), strict_coverage=coverage.get('strict', 'na'),
                             archive_coverage=coverage.get('archive', 'na')))
    return rows


def shift_labels(pos, subs):
    # Strict start/sub/other observations update the last delivered position. A shift
    # snapshot counts only if at least one continuing player's delivered role changes.
    strict = pos[pos.source == 'strict'].sort_values('seq', kind='stable')
    labels = []
    previous = {}
    for (period, t), snapshot in strict.groupby(['period', 't'], sort=False):
        shift = snapshot[snapshot.reason == 'shift']
        current = dict(zip(shift.player_id, shift.position))
        changed = {p for p, role in current.items() if p in previous and previous[p] != role}
        if changed:
            same_batch = subs[(subs.period == period) & ((subs.t - t).abs() <= 60)]
            labels.append((int(period), float(t), int(shift.seq.max()),
                           {p:current[p] for p in changed}, len(same_batch) > 0))
        previous.update(dict(zip(snapshot.player_id, snapshot.position)))
    return labels


def team_shifts(team, day, mid, hist, ev, roster, labels, halves):
    rows = []
    roles = dict(zip(roster.player_id, roster.role))
    for period, t, seq, changed, same_batch in labels:
        before = ev[ev.seq < seq]
        active_ids = set(active(roster, t, seq=seq).player_id)
        for p in sorted(set(changed) & active_ids):
            if roles[p] in ('GK', 'Goalkeeper'):
                continue
            pe = ev[(ev.player_id == p) & (ev.period == period) & (ev.seq > seq) & (ev.t >= t)]
            prior = hist.prior(team, p, roles[p], changed[p])
            prefix = counts(before.loc[before.player_id == p, 'z'])
            for horizon in (5, 15):
                rows.append(dict(date=day, match_id=mid, horizon=horizon, concurrent=same_batch,
                                 z=counts(pe.loc[pe.t < t + 60 * horizon, 'z']), prior=prior, prefix=prefix))
    return rows


def team_ticks(team, day, mid, hist, ev, roster, labels, halves):
    """5-minute clock, using counts and coarse pre-match priors only."""
    ticks = []
    roles = dict(zip(roster.player_id, roster.role))
    priors = {p: hist.prior(team, p, role) for p, role in roles.items()}
    for period, period_start in ((1, 0.), (2, 2700.)):
        ep = ev[ev.period == period]
        byp = {p: (h.t.to_numpy(), h.z.to_numpy(int)) for p, h in ep.groupby('player_id', sort=False)}
        end = float(halves.loc[halves.period == period, 'end_t'].iloc[0])
        known = [t for per,t,seq,changed,b in labels if per == period]
        for step, cutoff in enumerate(np.arange(period_start + 300, end, 300.), 1):
            prefix, recent, y, base, people = [], [], [], [], []
            for p in active(roster, cutoff, period=period).player_id:
                if roles[p] in ('GK', 'Goalkeeper'):
                    continue
                times, zs = byp.get(p, (np.array([]), np.array([], int)))
                i,j,k = np.searchsorted(times, [cutoff-300, cutoff, cutoff+300])
                prefix.append(counts(zs[:i])); recent.append(counts(zs[i:j]))
                y.append(counts(zs[j:k])); base.append(priors[p]); people.append(p)
            if not people:
                continue
            old, last, prior = np.stack(prefix), np.stack(recent), np.stack(base)
            pred = norm(20 * prior + old)
            # Count how far the last five minutes departed from the previous fit.
            # An updated posterior explains its own training block; only the threshold
            # is learned using this statistic, and the forecast scores the NEXT block.
            adapted = norm(4 * pred + last)
            discrepancy = float(np.sum(last * np.log(adapted/pred)) / max(1, last.sum()))
            ticks.append(dict(date=day,match_id=mid,team=team,period=period,step=step,t=cutoff,
                              people=people,old=old,last=last,prior=prior,y=np.stack(y),
                              discrepancy=discrepancy,truth=[x for x in known if cutoff-300 <= x < cutoff]))
    return ticks


def build(data, provider, marks, start, stop, ticks=False):
    fx, tables_by_match = tables(data, stop)
    hist = History()
    subs_rows, shifts, regular = [], [], []
    for day, daily in fx.groupby('date', sort=True):
        updates = []
        for mid in daily.match_id:
            e,r,p,s,h = [tables_by_match[name][0].get(mid, tables_by_match[name][1])
                         for name in ('actions','roster','positions','subs','halves')]
            if marks == 'pass':
                e = e[e.is_pass]
            e = e.sort_values(['period','t','seq'],kind='stable')
            for (team, who, role, position), z in e.groupby(['team_id','player_id','role','position'], dropna=False,sort=False):
                updates.append((team,who,role,position,counts(z.z)))
            if day < start:
                continue
            for team, roster in r.groupby('team_id', sort=False):
                ev, pos, substitutions = [df[df.team_id == team] for df in (e,p,s)]
                entries = team_subs(data.name,provider,team,day,mid,hist,ev,roster,pos,substitutions)
                end = float(h.loc[h.period == 2,'end_t'].item())
                for entry in entries:
                    entry['truncated'] = entry['t'] + 900 > end
                subs_rows.extend(entries)
                if provider == 'sb':
                    labels = shift_labels(pos,substitutions)
                    shifts.extend(team_shifts(team,day,mid,hist,ev,roster,labels,h))
                    if ticks:
                        regular.extend(team_ticks(team,day,mid,hist,ev,roster,labels,h))
        for entry in updates:
            hist.add(*entry)
    return pd.DataFrame(subs_rows), pd.DataFrame(shifts), regular

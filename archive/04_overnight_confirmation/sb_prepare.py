"""Normalize 2015/16 StatsBomb events. All timestamps use the provider's match clock."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import pandas as pd
import ujson

from sb_download import LEAGUES, REV


SCHEMAS = {
    'fixtures': 'match_id date home_id away_id',
    'actions': 'match_id team_id player_id role position z t period seq is_pass',
    'roster': 'match_id team_id player_id role start_t end_t role_source start_period end_period start_seq end_seq reg_start_t reg_end_t',
    'positions': 'match_id team_id player_id t seq period position source reason',
    'subs': 'match_id team_id entrant outgoing t m seq period',
    'halves': 'match_id period end_t',
}
SET_PIECES = {'Free Kick', 'Throw-in', 'Corner', 'Goal Kick', 'Kick Off'}
RED = {'Red Card', 'Second Yellow'}


def read(path):
    with gzip.open(path) as f:
        return ujson.loads(f.read())


def clock(stamp):
    result = 0.
    for part in stamp.split(':'):
        result = result * 60 + float(part)
    return result


def coarse(position_id):
    if position_id == 1:
        return 'GK'
    if 2 <= position_id <= 8:
        return 'DF'
    if position_id in (17, 21, 22, 23, 24, 25):
        return 'FW'
    if 9 <= position_id <= 20:
        return 'MD'
    raise ValueError(f'Unknown official position {position_id}')


def archive_reason(reason):
    if reason == 'Starting XI':
        return 'start'
    if reason == 'Tactical Shift':
        return 'shift'
    if reason.startswith('Substitution - On'):
        return 'sub'
    return 'other'


def build_match(match, root, rows, history, daily, qa, spatial):
    mid, date = match['match_id'], match['match_date']
    events = read(root/'events'/f'{mid}.json.gz')
    lineups = read(root/'lineups'/f'{mid}.json.gz')
    home = match['home_team']['home_team_id']
    away = match['away_team']['away_team_id']
    rows['fixtures'].append((mid, date, home, away))
    assert {team['team_id'] for team in lineups} == {home, away}
    assert all(a['index'] < b['index'] for a, b in zip(events, events[1:])), mid
    # One roster span for each actually observed starter/entrant. Temporary injury
    # departures split spans; players remain in the match-day roster after returning.
    current, role_for, strict = {}, {}, {}
    end_clock, sub_at = {}, {}
    seen_entrants = set()
    off = set()

    def close(key, period, t, seq):
        start = current.pop(key, None)
        if start is not None:
            start_period, start_t, start_seq = start
            assert start_seq < seq, (mid, key, start, seq)
            role, origin = role_for[key]
            reg_start = min(start_t, 2700. * start_period)
            reg_end = min(t, 2700. * period)
            rows['roster'].append((mid, *key, role, start_t, t, origin, start_period,
                                   period, start_seq, seq, reg_start, reg_end))

    for e in events:
        name, period, seq = e['type']['name'], e['period'], e['index']
        if period not in (1, 2):
            raise ValueError((mid, period))
        t = (period - 1)*2700. + clock(e['timestamp'])
        team = e['team']['id']
        who = e.get('player', {}).get('id')
        key = (team, who)
        if name in ('Starting XI', 'Tactical Shift'):
            for item in e['tactics']['lineup']:
                pid = item['player']['id']
                pos = item['position']
                k = team, pid
                strict[k] = coarse(pos['id'])
                reason = 'shift' if name == 'Tactical Shift' else 'start'
                rows['positions'].append((mid, *k, t, seq, period, pos['name'], 'strict', reason))
                if reason == 'start':
                    assert k not in role_for, (mid, k)
                    current[k] = (period, 0., seq)
                    role_for[k] = strict[k], 'starting_xi'
        elif name == 'Substitution':
            entrant = e['substitution']['replacement']['id']
            ek = team, entrant
            rows['subs'].append((mid, team, entrant, who, t, e['minute'], seq, period))
            sub_at[ek] = (t, seq, period)
            if key not in role_for:
                qa['sub_out_missing_start_record'] += 1
            close(key, period, t, seq)
            off.discard(key)
            if ek in current:
                qa['sub_entrant_already_active'] += 1
                close(ek, period, t, seq)
            current[ek] = (period, t, seq)
            if ek in strict:
                role_for[ek] = strict[ek], 'announced_tactics'
            elif history[entrant]:
                role_for[ek] = min(history[entrant], key=lambda k: (-history[entrant][k], k)), 'earlier_dates'
            else:
                role_for[ek] = 'UNK', 'unknown'
            seen_entrants.add(ek)
            qa['sub_role_' + role_for[ek][1]] += 1
        elif name == 'Player Off':
            if who is not None:
                if key in current:
                    close(key, period, t, seq)
                    off.add(key)  # Explicit Player On may reverse even a permanent departure.
                    qa['player_off'] += 1
        elif name == 'Player On':
            if key in off:
                off.remove(key)
                current[key] = (period, t, seq)
                qa['player_on'] += 1
            elif key not in current:
                qa['unmatched_player_on'] += 1
        if any(e.get(field, {}).get('card', {}).get('name') in RED for field in ('foul_committed', 'bad_behaviour')):
            close(key, period, t, seq)
            off.discard(key)
            qa['red_card_events'] += 1
        if name == 'Half End':
            end_clock[period] = max(end_clock.get(period, 0.), t)
        if name != 'Pass':
            continue
        pt = e['pass'].get('type', {}).get('name', 'Regular')
        qa['pass_type_' + pt] += 1
        if pt in SET_PIECES:
            continue
        if who is None or 'location' not in e or 'position' not in e:
            qa['discard_pass_missing_player_location_or_position'] += 1
            continue
        x, y = e['location']
        assert 0 <= x <= 120 and 0 <= y <= 80, (mid, x, y)
        z = 3*min(int(x/40), 2) + min(int(y*3/80), 2)
        pos = e['position']
        role = coarse(pos['id'])
        rows['actions'].append((mid, team, who, role, pos['name'], z, t, period, seq, True))
        daily[who][role] += 1
        if date < '2016-01-01' and pos['id'] in (1, 2, 6):
            spatial[pos['name']].append((x, y))
        if key not in current:
            qa['pass_outside_event_roster_at_issue'] += 1

    assert end_clock.keys() == {1, 2}, (mid, end_clock)
    for key in list(current):
        close(key, 2, end_clock[2], events[-1]['index']+1)
    rows['halves'].extend((mid, period, t) for period, t in sorted(end_clock.items()))
    for team in lineups:
        for player in team['lineup']:
            k = team['team_id'], player['player_id']
            for spell in player['positions']:
                why = archive_reason(spell['start_reason'])
                t, seq, period = clock(spell['from']), -1, spell['from_period']
                # Lineups store whole match-clock seconds. At entry recover exact
                # event time where its published whole second agrees.
                if why == 'sub' and k in sub_at:
                    exact_t, event_seq, event_period = sub_at[k]
                    if abs(t - exact_t) < 1.001 and period == event_period:
                        t, seq = exact_t, event_seq
                    else:
                        qa['archive_sub_clock_disagreement'] += 1
                rows['positions'].append((mid, *k, t, seq, period, spell['position'], 'archive', why))
    if len([k for k, (_, src) in role_for.items() if src == 'starting_xi']) != 22:
        qa['non22_starting_xi_matches'] += 1
    qa['sub_with_prior_strict_snapshot'] += sum(1 for k in seen_entrants if role_for[k][1] == 'announced_tactics')


def main(cache, league, out):
    root = cache/REV/league
    matches = sorted(read(root/'fixtures.json.gz'), key=lambda m: (m['match_date'], m['match_id']))
    assert len(matches) == LEAGUES[league][1]
    rows = {name: [] for name in SCHEMAS}
    history, qa, spatial = defaultdict(Counter), Counter(), defaultdict(list)
    for date, games in groupby(matches, key=lambda m: m['match_date']):
        daily = defaultdict(Counter)
        for match in games:
            build_match(match, root, rows, history, daily, qa, spatial)
        for pid, counts in daily.items():
            history[pid].update(counts)
        if len(rows['fixtures']) % 50 < 5:
            print(f'{league}: {date}, {len(rows["fixtures"])} fixtures', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, columns in SCHEMAS.items():
        frame = pd.DataFrame.from_records(rows.pop(name), columns=columns.split())
        sizes[name] = len(frame)
        if name == 'roster':
            assert frame.end_seq.gt(frame.start_seq).all()
            assert frame.reg_end_t.ge(frame.reg_start_t).all()
            q = frame.sort_values(['match_id','team_id','player_id','start_seq'])
            prev = q.groupby(['match_id','team_id','player_id']).end_seq.shift()
            assert not (prev > q.start_seq).any()
        part = out / (name + '.part')
        frame.to_parquet(part, index=False)
        part.replace(out / (name + '.parquet'))
    avgs = {p: dict(zip(('x', 'y'), np.mean(xy, axis=0).tolist())) for p, xy in spatial.items()}
    assert avgs['Left Back']['y'] < avgs['Right Back']['y'] and avgs['Goalkeeper']['x'] < 40
    result = dict(league=league, commit=REV, dates=[matches[0]['match_date'], matches[-1]['match_date']],
                  row_counts=sizes, source_checks=qa, development_position_means=avgs,
                  notes=['Only provider Pass excluding five named dead-ball restarts. The start location is used.',
                         'Coordinates point toward increasing x with left flank at low y. z = 3*x_bin + y_bin.',
                         'Strict fine role consists of Starting XI and Tactical Shift snapshots in event index order.',
                         'Archive fine role uses retrospective lineup intervals, generally at whole seconds.',
                         'Entrant coarse role is the latest previously announced tactic or the mode of this player’s pass-event roles in this league on strictly earlier dates. Unseen players use UNK.',
                         'Roster intervals use substitution, card, and Player Off/On events, from start_seq inclusive to end_seq exclusive. Compare (period,t) at clock cutoffs to avoid first-half stoppage overlap. reg_start_t/reg_end_t give regulation-only exposure.'])
    part = out/'audit.part'
    part.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    part.replace(out/'audit.json')
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--league', required=True, choices=LEAGUES)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    main(args.cache, args.league, args.out)

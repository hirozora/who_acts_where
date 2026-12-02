"""Source-layer QA. This script scores no predictions and fits no outcome models."""
import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from sb_download import REV
from sb_prepare import read


def audit(cache, league, data):
    fixtures, acts, roster, pos, subs, halves = [
        pd.read_parquet(data/(name+'.parquet'))
        for name in ('fixtures', 'actions', 'roster', 'positions', 'subs', 'halves')]
    keys = ['match_id', 'team_id', 'player_id']
    assert not fixtures.match_id.duplicated().any()
    assert halves.groupby('match_id').period.nunique().eq(2).all()
    assert acts.is_pass.all() and acts.z.between(0, 8).all()
    # Event order gives the unambiguous comparison over half-time and ties.
    membership = acts[keys + ['seq']].merge(roster[keys + ['start_seq', 'end_seq']], how='left')
    inside = (membership.start_seq <= membership.seq) & (membership.seq < membership.end_seq)
    count = membership.assign(active=inside).groupby(['match_id', 'seq']).active.sum()
    assert count.eq(1).all() and len(count) == len(acts)

    # Check that the role stamped at entry is available under the published timeline.
    new = subs.rename(columns={'entrant': 'player_id'}).merge(
        roster, left_on=keys+['seq'], right_on=keys+['start_seq'], validate='one_to_one')
    assert len(new) == len(subs)
    before = acts.merge(fixtures[['match_id','date']], on='match_id', validate='many_to_one')
    historical = before.groupby(['date','player_id','role']).size().rename('n').reset_index()
    hist_by_day = dict(tuple(historical.groupby('date')))
    start_day = new.merge(fixtures[['match_id','date']], on='match_id', validate='many_to_one')
    daily = dict(tuple(start_day.groupby('date')))
    decisions = pos[pos.source == 'strict']
    assert set(decisions.reason.unique()) <= {'start', 'shift'}
    strict_by_player = {k:g.sort_values('seq') for k,g in decisions.groupby(keys)}
    prior_counts = {}
    known_fine = {'entrant':0, 'outgoing':0}
    mismatch = 0
    for day in sorted(fixtures.date.unique()):
        if day in daily:
            for s in daily[day].itertuples():
                for label, player in [('outgoing',s.outgoing),('entrant',s.player_id)]:
                    seen = strict_by_player.get((s.match_id,s.team_id,player))
                    if seen is not None and (seen.seq <= s.seq).any():
                        known_fine[label] += 1
                assert s.role_source in ('earlier_dates','unknown','announced_tactics')
                hist = prior_counts.get(s.player_id, {})
                if s.role_source != 'announced_tactics':
                    expected = min(hist, key=lambda k: (-hist[k], k)) if hist else 'UNK'
                    mismatch += int(s.role != expected)
        if day in hist_by_day:
            for item in hist_by_day[day].itertuples():
                h = prior_counts.setdefault(item.player_id, {})
                h[item.role] = h.get(item.role, 0) + item.n
    assert mismatch == 0

    fix_raw = read(cache/REV/league/'fixtures.json.gz')
    offered = {(r['home_team']['home_team_name'], r['away_team']['away_team_name']) for r in fix_raw}
    clubs = {t for pair in offered for t in pair}
    theoretical = set(itertools.permutations(clubs, 2))
    result = {'commit':REV, 'league':league, 'fixtures':len(fixtures),
              'expected_home_away_pairings_missing':sorted(theoretical - offered),
              'qualifying_passes_with_unique_active_actor':len(count),
              'substitutions':len(new), 'entrant_coarse_role_audit_mismatches':mismatch,
              'subs_with_strict_fine_at_issue':known_fine,
              'historical_entrant_role_available':int((new.role_source == 'earlier_dates').sum()),
              'cross_half_roster_spans_with_overlapping_nominal_clock':int((roster.end_t < roster.start_t).sum()),
              'official_sources':[
                'https://github.com/statsbomb/open-data/tree/' + REV,
                'https://github.com/statsbomb/open-data/blob/' + REV + '/doc/StatsBomb%20Open%20Data%20Specification%20v1.1.pdf',
                'https://support.wyscout.com/matches-wyid-events']}
    (data/'source_audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--league', required=True, choices=('eng','fra'))
    p.add_argument('--data', required=True, type=Path)
    a = p.parse_args()
    audit(a.cache, a.league, a.data)

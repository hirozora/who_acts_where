"""Recompute both primary effects using the two countries' match-level score files only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
assert (root/'logs/confirmation.exit').read_text().strip() == '0'
regular = 'regular/coarse/early/pregame_matched/events'
subs = 'sub/coarse/all/0/15/C-B/nll_sum'


def interval(draws, effect):
    lo, hi = np.quantile(draws, [.025, .975])
    tail = np.count_nonzero(np.abs(draws - effect) >= np.abs(effect))
    return dict(gain=effect, lo=float(lo), hi=float(hi), p_centered=(1+tail)/(len(draws)+1))


def paired(rows, ids, old, new, den):
    loss = rows.pivot(index='match_id', columns='model', values='nll_sum')[[old,new]]
    n = rows.pivot(index='match_id', columns='model', values=den)[[old,new]]
    assert set(loss.index) <= set(ids) and np.isfinite(loss).all().all()
    assert np.array_equal(n[old], n[new])
    loss = loss.reindex(ids, fill_value=0)
    n = n.reindex(ids, fill_value=0)[old].to_numpy()
    return loss[old].to_numpy(), loss[new].to_numpy(), n


result, sampled = {}, {}
for country, expected, seed in [('ita',121,20261202),('esp',127,20261203)]:
    folder = root/'scores'/f'wy_{country}_pass'
    r = pd.read_csv(folder/'regular/regular_match.csv')
    s = pd.read_csv(folder/'subshift/per_match.csv')
    schedule = r[['date','match_id']].drop_duplicates().sort_values(['date','match_id'])
    ids = schedule.match_id.to_numpy()
    assert len(ids) == len(set(ids)) == expected
    assert schedule.date.between('2017-12-01','2018-02-28').all()
    r = r[(r.view=='coarse') & (r.band=='early')]
    s = s[(s.task=='sub') & (s.view=='coarse') & (s.scope=='all') & (s.k==0) & (s.horizon==15)]
    weights = np.random.default_rng(seed).multinomial(expected,np.full(expected,1/expected),size=5000)
    result[country], sampled[country] = {}, {}
    for key, (old, new, n) in [(regular,paired(r,ids,'pregame_matched','gate','events')),
                               (subs,paired(s,ids,'B','C','actions'))]:
        denom = int(n.sum())
        total_diff = (old-new).sum()
        gain = total_diff/denom
        sampled_n = (weights*n).sum(axis=1)
        assert sampled_n.min() > 0
        draws = (weights*(old-new)).sum(axis=1) / sampled_n
        details = dict(matches=len(ids), effective_matches=int((n>0).sum()), n=denom,
                       old=float(old.sum()/denom), new=float(new.sum()/denom),
                       **interval(draws,float(gain)))
        result[country][key] = details
        sampled[country][key] = draws

result['equal'] = {}
for key in (regular,subs):
    a, b = result['ita'][key], result['esp'][key]
    draws = (sampled['ita'][key]+sampled['esp'][key])/2
    result['equal'][key] = dict(**{v: a[v]+b[v] for v in ('matches','effective_matches','n')},
                                **{v: (a[v]+b[v])/2 for v in ('old','new')},
                                **interval(draws,(a['gain']+b['gain'])/2))
pair = sorted(result['equal'].values(),key=lambda x:x['p_centered'])
pair[0]['p_holm'] = min(1,2*pair[0]['p_centered'])
pair[1]['p_holm'] = max(pair[0]['p_holm'],pair[1]['p_centered'])
published = pd.read_csv(root/'tables/primary.csv').set_index('contrast')
assert set(published.index) == {regular,subs}
for key, details in result['equal'].items():
    details['reject_05'] = details['p_holm'] <= .05
    for field, value in details.items():
        np.testing.assert_allclose(value,published.loc[key,field],rtol=1e-10,atol=1e-12)
result['qa'] = {'matched_primary_csv':True, 'bootstrap_seeds':[20261202,20261203],
                'replicates':5000,'weighting':'equal country, within-country ratio of sums',
                'data_inputs':'Four per-match pass score files; compared combined values with primary.csv.'}
dest = root/'logs/confirmation_independent.json'
dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['equal'],indent=2))

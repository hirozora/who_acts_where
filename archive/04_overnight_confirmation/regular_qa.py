"""Independent aggregation checks of early-window StatsBomb scores in the two registered leagues."""
import argparse
import json
from pathlib import Path

from regular import forecasts
from regular_data import windows
import numpy as np
import pandas as pd


VIEWS = ('strict','archive','coarse')
METHODS = ('gate','pregame_matched')
METRICS = ['windows','events','nll_sum','attacking_events','attacking_hits','fine_known','named_slots',
           'common_fine_slots','common_fine_events','common_fine_nll_sum']


def projected(static, live):
    # An independent two-dimensional implementation with reversed projection order.
    named = static[:-1].copy()
    target_row = live[:-1].sum(axis=1,keepdims=True)
    target_col = live[:-1].sum(axis=0,keepdims=True)
    for _ in range(1000):
        named *= target_row/named.sum(axis=1,keepdims=True)
        named *= target_col/named.sum(axis=0,keepdims=True)
        if np.abs(named.sum(axis=1,keepdims=True)-target_row).max() < 1e-14:
            break
    else:
        raise AssertionError('Independent IPF failed to converge')
    return np.vstack((named,live[-1]))


def attack_hits(p,counts):
    s = p[:-1,6:].ravel()
    y = counts[:-1,6:].ravel()
    fifth = np.sort(s)[-5]
    return float(y[s>fifth].sum() + y[s==fifth].sum()*(5-sum(s>fifth))/sum(s==fifth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data','score-dir','model','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    if a.data.name not in ('sb_eng','sb_fra'):
        raise ValueError('Only registered StatsBomb English/French league QA')
    scores=pd.read_csv(a.score_dir/'regular_match.csv').query('band=="early" and model in @METHODS')
    keys=['match_id','view','model']
    expected=scores.set_index(keys).sort_index()
    frozen=json.loads(a.model.read_text())
    meta=json.loads((a.score_dir/'regular_summary.json').read_text())
    cells=pd.read_parquet(a.score_dir/'regular_windows.parquet',filters=[('cut','in',[15,30])])
    cells['event_logloss']=-cells['count']*np.log(cells.prob)
    assert set(cells.view)=={'strict'}
    norm_error=float((cells.groupby(['match_id','team_id','cut']).prob.sum()-1).abs().max())
    assert norm_error<1e-12
    primary=expected.xs(('strict','gate'),level=('view','model')).sort_index()
    sums=cells.groupby('match_id')[['count','event_logloss']].sum().sort_index()
    np.testing.assert_array_equal(primary.events,sums['count'])
    np.testing.assert_allclose(primary.nll_sum,sums.event_logloss,rtol=1e-12)
    rows=[]
    for w in windows(a.data,'pass',meta['start'],meta['stop'],VIEWS,'sb',audit=False):
        if w.cut>30:
            continue
        p=forecasts(w,frozen)
        for name,table in [('gate',p['gate']),('pregame_matched',projected(p['pregame'],p['gate']))]:
            loss=-np.log(table)*w.target
            rows.append([w.match_id,w.view,name,1,w.target.sum(),loss.sum(),w.target[:,6:].sum(),attack_hits(table,w.target),
                         w.fine_count,len(w.ids),w.common_fine.sum(),w.target[:-1][w.common_fine].sum(),loss[:-1][w.common_fine].sum()])
    replay=pd.DataFrame(rows,columns=keys+METRICS).groupby(keys).sum().sort_index()
    pd.testing.assert_index_equal(replay.index,expected.index)
    np.testing.assert_allclose(replay[METRICS],expected[METRICS],rtol=1e-10,atol=1e-8)
    nll_gap=float((replay.nll_sum-expected.nll_sum).abs().max())
    support={}
    for field in ('common_fine_slots','common_fine_events','named_slots','events','windows'):
        panel=replay.xs('gate',level='model')[field].unstack('view')
        np.testing.assert_array_equal(panel.strict,panel.archive)
        np.testing.assert_array_equal(panel.strict,panel.coarse)
        support[field]=int(panel.strict.sum())
    report=dict(league=a.data.name,matches=len(primary),norm_error=norm_error,max_match_loss_difference=nll_gap,
        views=list(VIEWS),replayed_methods=list(METHODS),**support,
        position_slots={v:int(replay.xs((v,'gate'),level=('view','model')).fine_known.sum()) for v in VIEWS})
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':
    main()

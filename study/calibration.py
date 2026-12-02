"""S5. Reliability of the forecast probability assigned to each eligible actor-zone cell."""
import argparse

import numpy as np
import pandas as pd

import core

BINS=np.array([0,.001,.002,.005,.01,.02,.05,.1,.2,.5,1.])


def run(source,stage):
    root=core.ROOT/'results'/stage/source
    if stage=='confirm' and not (core.ROOT/'FROZEN.json').exists():
        raise ValueError('Unfrozen confirmation')
    leagues=core.LEAGUES[source] if stage=='confirm' else (('eng','fra','ger') if source=='wys' else ('eng',))
    frames=[]
    for league in leagues:
        p=core.load_panel(core.folder(source,league)/'panel.npz')
        for family,models in [('core',['M1','M5']),('sequence',['M7'])]:
            with np.load(root/f'{family}_probs_{league}.npz') as f:
                rows=f['index']
                if not np.all(p['split'][rows]==stage): raise ValueError('Mixed score periods')
                y=p['y'][rows]
                n=y.sum((1,2))
                mask=p['active'][rows,:,None]
                match=p['match_id'][rows]
                for model in models:
                    q=f[model].astype(float)
                    if not np.allclose(q.sum((1,2)),1.,atol=1e-6): raise ValueError(model)
                    idx=np.searchsorted(BINS[1:-1],q,side='right')
                    for k in range(len(BINS)-1):
                        sel=(idx==k)&mask
                        observed=(sel*y).sum((1,2))
                        expected=n*(sel*q).sum((1,2))
                        den=n*sel.sum((1,2))
                        s=pd.DataFrame(dict(match_id=match,model_sum=observed,reference_sum=expected,
                                            gain_sum=observed-expected,events=den)).groupby('match_id',as_index=False).sum()
                        frames.append(s.assign(league=league,experiment='S5',stratum=f'{BINS[k]:g}–{BINS[k+1]:g}',
                                      model=model,reference='observed',metric='observed_minus_forecast'))
    pd.concat(frames,ignore_index=True).to_csv(root/'calibration_matches.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['dev','confirm'])
    parser.add_argument('source',choices=['wys','sb'])
    a=parser.parse_args()
    run(a.source,a.stage)

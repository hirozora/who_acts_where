"""Reconstruct primary scores and match-bootstrap intervals from the new study's probability tables."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
B=5000


def compare(a,b,where,atol=2e-9):
    np.testing.assert_allclose(a,b,rtol=2e-12,atol=atol,err_msg=where)


def scale_margins(src,anchor):
    # Initialize the row/column factors only, scale the source by their product.
    # Zero padding has zero target mass; its factor can be held at one.
    s=src[:,:-1]
    t=anchor[:,:-1]
    rows=t.sum(2)
    cols=t.sum(1)
    v=np.ones_like(cols)
    u=np.ones_like(rows)
    for _ in range(500):
        den=np.einsum('bij,bj->bi',s,v)
        u=np.divide(rows,den,out=np.ones_like(den),where=den>0)
        den=np.einsum('bij,bi->bj',s,u)
        v=cols/den
        q=u[:,:,None]*s*v[:,None,:]
        if np.max(np.abs(q.sum(2)-rows))<1e-12:
            break
    else:
        raise AssertionError('Independent diagonal matrix scaling failed to converge')
    return np.concatenate((q,anchor[:,-1:]),axis=1)


def scores(prob,y,active):
    mass=prob.sum(2)
    safe_prob=np.where(active[:,:,None],prob,1.)
    safe_mass=np.where(active,mass,1.)
    conditional=safe_prob/safe_mass[:,:,None]
    loss=-(y*np.log(safe_prob)).sum((1,2))
    actor=-(y.sum(2)*np.log(safe_mass)).sum(1)
    zone=-(y*np.log(conditional)).sum((1,2))
    compare(actor+zone,loss,'probability factorization',1e-10)
    return dict(joint=loss,actor=actor,zone=zone)


def top_five(q,y,active):
    result=[]
    # A stable order of ties is arbitrary, so average over the last tie rather than break by slot.
    for prob,target,named in zip(q,y,active):
        p=prob[named].ravel()
        v=target[named].ravel()
        bound=np.sort(p)[-5]
        top=p>bound
        ties=p==bound
        result.append(v[top].sum()+(5-top.sum())*v[ties].mean())
    return np.array(result)


def study(stage,provider):
    if stage=='confirm' and not (ROOT/'FROZEN.json').exists():
        raise ValueError('The confirmation run must be frozen.')
    prefix={'sb':'sb','wys':'wy'}[provider]
    here=ROOT/'results'/stage
    src=here/provider
    win=pd.read_parquet(src/'core_windows.parquet')
    published=pd.read_csv(here/'statistics'/f'{provider}_contrasts.csv')
    if win.duplicated(['league','match_id','team_id','cut','model']).any():
        raise ValueError('Repeated scored row')
    pair=[('D1','M5','M1','joint'),('D1','M5','M1','actor'),('D1','M5','M1','zone'),
          ('D2','M5','M1_liveMargins','joint'),('D2','M5_staticMargins','M1','joint')]
    if provider=='sb':
        pair.extend([('D5','M5_fine','M1_fine','zone'),('D5','M5','M1_fine','zone')])
    by_league={}
    checks=0
    total=0
    cohort={}
    max_mass=0.
    scope='all'
    for league in sorted(win.league.unique()):
        model_rows=win[win.league==league]
        with np.load(ROOT/'data'/f'{prefix}_{league}'/'panel.npz',allow_pickle=False) as p:
            ix=np.flatnonzero(p['split']==stage)
            y=p['y'][ix]
            active=p['active'][ix].astype(bool)
            ids=pd.DataFrame(dict(match_id=p['match_id'][ix],team_id=p['team_id'][ix],cut=p['minute'][ix],date=p['date'][ix]))
        with np.load(src/f'core_probs_{league}.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['index'],ix)
            tables={k:f[k] for k in ('M1','M5','M1_fine','M5_fine')}
        raw_names=tuple(tables)
        tables['M1_liveMargins']=scale_margins(tables['M1'],tables['M5'])
        tables['M5_staticMargins']=scale_margins(tables['M5'],tables['M1'])
        windows={}
        named=active.copy()
        named[:,-1]=False
        for name,q in tables.items():
            # Comparisons to the official IPF run are numerical, as its stopping tolerance is 1e-10.
            err=float(np.abs(q.sum((1,2))-1).max())
            max_mass=max(max_mass,err)
            assert err<3e-10 and np.isfinite(q).all() and (q[active]>0).all() and (q[~active]==0).all()
            fields=scores(q,y,active)
            cols=ids.merge(model_rows[model_rows.model==name],on=['match_id','team_id','cut','date'],validate='one_to_one',how='left')
            assert len(cols)==len(ix) and cols.events.notna().all()
            for k,v in fields.items():
                compare(cols[k].to_numpy(),v,f'{league}.{name}.{k}',atol=2e-7 if name not in raw_names else 2e-9)
            if name in raw_names:
                compare(cols['full_hits'],top_five(q,y,named),f'{league}.{name}.full_hit')
                compare(cols['attack_hits'],top_five(q[:,:,6:],y[:,:,6:],named),f'{league}.{name}.attack_hit')
            np.testing.assert_array_equal(cols['events'].to_numpy(),y.sum((1,2)))
            np.testing.assert_array_equal(cols['other_events'].to_numpy(),y[:,-1].sum(1))
            windows[name]=fields
            checks+=len(cols)
        match=ids[['match_id','date']].drop_duplicates().sort_values(['date','match_id'])
        assert (ids.groupby('match_id').size()==8).all()
        counts=pd.Series(y.sum((1,2)),index=ids.match_id).groupby(level=0).sum().loc[match.match_id].to_numpy()
        b_rng=np.random.default_rng(np.random.SeedSequence([20261202,zlib.crc32(f'{scope}.{league}'.encode())]))
        n=len(match)
        weights=b_rng.multinomial(n,np.full(n,1/n),size=B)
        den=weights@counts
        values={}
        for exp,new,old,met in pair:
            delta=windows[old][met]-windows[new][met]
            sums=pd.Series(delta,index=ids.match_id).groupby(level=0).sum().loc[match.match_id].to_numpy()
            point=sums.sum()/counts.sum()
            draws=weights@sums/den
            take=published[(published.scope==scope)&(published.league==league)&(published.experiment==exp)&
                (published.stratum=='all')&(published.model==new)&(published.reference==old)&(published.metric==met)]
            assert len(take)==1
            comparison=np.r_[point,np.quantile(draws,[.025,.975])]
            compare(take[['gain','lo95','hi95']].to_numpy()[0],comparison,f'{league}.{exp}.{new}.{old}.{met}',atol=2e-9)
            values[exp,new,old,met]=point,draws
        by_league[league]=values
        cohort[league]=dict(matches=n,windows=len(ix),events=int(counts.sum()),other_events=int(y[:,-1].sum()))
        total+=len(ix)
    pooled={}
    for k in pair:
        exp,new,old,met=k
        pt=np.mean([vals[k][0] for vals in by_league.values()])
        reps=np.mean([vals[k][1] for vals in by_league.values()],axis=0)
        take=published[(published.scope==scope)&(published.league=='equal')&(published.experiment==exp)&
            (published.stratum=='all')&(published.model==new)&(published.reference==old)&(published.metric==met)]
        assert len(take)==1
        summary=np.r_[pt,np.quantile(reps,[.025,.975])]
        compare(take[['gain','lo95','hi95']].to_numpy()[0],summary,str(k),atol=2e-9)
        pooled['.'.join(k)]=dict(gain=pt,lo95=summary[1],hi95=summary[2])
    return dict(stage=stage,provider=provider,windows=total,model_window_rows_recomputed=checks,
                cohort=cohort,max_total_mass_error=max_mass,whole_match_draws=B,all_leagues_equal_weight=pooled)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('dev','confirm'))
    parser.add_argument('provider',choices=('wys','sb'))
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.write_text(json.dumps(study(args.stage,args.provider),allow_nan=False,indent=2)+'\n')

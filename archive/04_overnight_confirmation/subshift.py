"""Frozen English parameters for entry forecasts and tactical-change experiments."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from subshift_panel import build, counts, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'substitution_transfer'))
from models import (PREFIXES, STRENGTHS, arrays, check_nesting, fit_d, fit_mix,
                    loss, predictions, update)
from experiment import top3

SEED = 86714
BOOT = 5000
DISCOUNTS = {'keep': 1., 'half': .5, 'reset': 0.}


def dump(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')


def fit_sub(frame, split):
    a = arrays(frame[frame.date < split])
    valid = frame[frame.date >= split]
    b = arrays(valid)
    c = arrays(frame)
    mixture = fit_mix(a, None)
    trials = []
    for k in STRENGTHS:
        spec = dict(B=mixture, C_strength=k, D_strength=k, C=fit_mix(a,k), D=fit_d(a,mixture,k))
        p = predictions(b,spec)
        trials.append({m: float(loss(p[m], b['labels']).sum()) for m in ('C','D')})
    ck,dk = [STRENGTHS[min(range(len(trials)), key=lambda i: trials[i][m])] for m in ('C','D')]
    mixture = fit_mix(c,None)
    def prefix_nll(k):
        total = 0.
        for prefix in PREFIXES[1:]:
            seen = np.stack([counts(z[:prefix]) for z in valid.zones])
            total += loss(update(b['own'],seen,k), b['labels']-seen).sum()
        return total
    cfg = dict(B=mixture, C_strength=ck, D_strength=dk, C=fit_mix(c,ck), D=fit_d(c,mixture,dk),
               entrant_strength=min(STRENGTHS, key=prefix_nll))
    check_nesting(c,cfg)
    return cfg


def totals(mid, y, probs, **info):
    n = y.sum(1)
    # Aggregate before appending rows to keep memory independent of player/window counts.
    scored = pd.DataFrame({'match_id': np.asarray(mid), 'actions': n, 'eligible': 1,
                           'positive': (n>0).astype(int)})
    for m,p in probs.items():
        scored[m + '_nll'] = loss(p,y)
        scored[m + '_top3'] = top3(p,y)
    summed = scored.groupby('match_id',sort=False).sum().reset_index()
    out = []
    for m in probs:
        df = summed[['match_id','actions','eligible','positive',m+'_nll',m+'_top3']].copy()
        df.columns = ['match_id','actions','eligible','positive','nll_sum','top3_sum']
        out.append(df.assign(model=m, **info))
    return pd.concat(out, ignore_index=True)


def score_sub(frame, params):
    output = []
    for view,f in frame.groupby('view'):
        x = arrays(f)
        cfg = params[view]
        check_nesting(x,cfg)
        predicted = predictions(x,cfg)
        fake = predictions(x,cfg,peer=True)
        replaced = predictions(dict(x,out=x['peer_pre'],live=x['peer_live']),cfg)
        matched = np.stack(f.peer_pre.map(lambda p: p is not None))
        groups = {'all': np.ones(len(f),bool), 'matched': matched,
                  'same_role': x['same'], 'different_role': ~x['same'],
                  'cold': np.array(f.cold), 'single': np.array(f.batch_size == 1), 'batch': np.array(f.batch_size > 1)}
        # These masks use identical substitute IDs in coarse, strict and archive comparisons.
        if view in ('strict','archive') or len(params)>1:
            groups.update({'strict_'+v: np.array(f.strict_coverage == v) for v in ('both','out_only','in_only','neither')})
            groups['common_both'] = np.array((f.strict_coverage=='both') & (f.archive_coverage=='both'))
            groups.update({'archive_'+v: np.array(f.archive_coverage==v) for v in ('both','out_only','in_only','neither')})
        for prefix in PREFIXES:
            seen = np.stack([counts(z[:prefix]) for z in f.zones])
            future = x['labels'] - seen
            for scope,mask in groups.items():
                eligible = mask & (x['labels'].sum(1) >= prefix)
                if not eligible.any():
                    continue
                ps = {**predicted}
                if scope == 'matched':
                    ps.update(peer_C=fake['C'],peer_D=fake['D'],
                              peer_B_static=replaced['B'],peer_C_full=replaced['C'],peer_D_full=replaced['D'])
                ps = {m: update(p[eligible],seen[eligible],cfg['entrant_strength']) for m,p in ps.items()}
                output.append(totals(f.match_id[eligible],future[eligible],ps,
                                     task='sub',scope=scope,view=view,k=prefix,horizon=15))
    return output


def shift_arrays(f):
    return [np.stack(f[a]) for a in ('z','prior','prefix')]


def score_shift(f, k):
    stats = []
    for horizon,hf in f.groupby('horizon'):
        for scope, sel in [('all', np.ones(len(hf),bool)), ('isolated',~hf.concurrent),('batch', hf.concurrent)]:
            sf = hf[sel]
            if sf.empty:
                continue
            y,p,n = shift_arrays(sf)
            ps = {m:norm(k*p + d*n) for m,d in DISCOUNTS.items()}
            stats.append(totals(sf.match_id,y,ps,task='shift',scope=scope,view='strict',k=0,horizon=int(horizon)))
    return stats


def interval(numerator, denominator, boot=BOOT):
    numerator,denominator = np.asarray(numerator),np.asarray(denominator)
    keep = denominator > 0
    ns,ds = numerator,denominator
    if not keep.any():
        return None
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(ds),size=(boot,len(ds)))
    total_n = ds[idx].sum(1)
    supported = total_n > 0
    samples = ns[idx].sum(1)[supported]/total_n[supported]
    return dict(value=float(ns.sum()/ds.sum()), lo=float(np.quantile(samples,.025)),
                hi=float(np.quantile(samples,.975)), games=int(keep.sum()), actions=int(ds.sum()))


def fit_shift(f, split, valid_matches):
    train = f[(f.date < split) & (f.horizon == 15) & ~f.concurrent]
    val = f[(f.date >= split) & (f.horizon == 15) & ~f.concurrent]
    # The old model chooses its strength first; both alternatives face this optimized baseline.
    if train.empty or val.empty:
        return dict(strength=20,discount='keep',gate=False,reason='insufficient isolated change windows')
    y,p,n = shift_arrays(train)
    k = min([5,10,20,40,80],key=lambda v:loss(norm(v*p + n),y).sum())
    name = min(['half','reset'],key=lambda m:loss(norm(k*p+DISCOUNTS[m]*n),y).sum())
    y,p,n = shift_arrays(val)
    match = pd.DataFrame({'match':val.match_id,'num':loss(norm(k*p+n),y)-loss(norm(k*p+DISCOUNTS[name]*n),y),
                          'den':y.sum(1)}).groupby('match').sum()
    match = match.reindex(valid_matches,fill_value=0)
    ci = interval(match.num,match.den)
    passed = bool(ci and ci['games']>=20 and ci['lo']>0)
    return dict(strength=k,discount=name,gate=passed,development_vs_keep=ci)


def online(ticks, threshold, k, discount, rows=False):
    last, previous, change_prefix = None, -100, {}
    diagnostics, scores = [], []
    for tick in ticks:
        mid, team, per = tick['match_id'],tick['team'],tick['period']
        key = (mid,team,per)
        if key != last:
            previous, change_prefix = -100, {}
        last = key
        alert = tick['discrepancy'] >= threshold and tick['step'] - previous >= 2
        truth = tick['truth']
        if alert:
            previous = tick['step']
            change_prefix = dict(zip(tick['people'],tick['old']+tick['last']))
        diagnostics.append(dict(match_id=mid,team=team,period=per,t=tick['t'],alarms=int(alert),
                                detected=int(alert and bool(truth)),truth=len(truth),
                                delay=tick['t']-max(truth) if alert and truth else 0.))
        if rows:
            total = tick['old'] + tick['last']
            mem = np.stack([change_prefix.get(p, np.zeros(9)) for p in tick['people']])
            ps = {'keep':norm(k*tick['prior'] + total), 'detector':norm(k*tick['prior'] + total - (1-discount)*mem)}
            for scope in (['all','after_shift'] if truth else ['all']):
                for model,p in ps.items():
                    y = tick['y']
                    scores.append(dict(match_id=mid,task='online',scope=scope,view='events',k=0,horizon=5,
                                       model=model,actions=y.sum(),eligible=len(y),positive=(y.sum(1)>0).sum(),
                                       nll_sum=loss(p,y).sum(),top3_sum=top3(p,y).sum()))
    return pd.DataFrame(diagnostics),scores


def fit_online(ticks, split, cfg):
    tr = [t['discrepancy'] for t in ticks if t['date'] < split]
    va = [t for t in ticks if t['date'] >= split]
    vals = []
    for threshold in np.quantile(tr,[.5,.7,.85,.95]):
        d,_ = online(va,threshold,cfg['strength'],DISCOUNTS[cfg['discount']])
        f1 = 2*d.detected.sum()/max(1,d.alarms.sum()+d.truth.sum())
        vals.append((float(f1),float(threshold)))
    return max(vals)[1]


KEYS = ['task','view','scope','k','horizon']


def paired(df, match_ids=None):
    rows = []
    for key,group in df.groupby(KEYS):
        by = {m:x.set_index('match_id').sort_index() for m,x in group.groupby('model')}
        for new,old in [('B','A'),('C','B'),('D','B'),('D','C'),('C','peer_C'),('D','peer_D'),
                        ('B','peer_B_static'),('C','peer_C_full'),('D','peer_D_full'),
                        ('half','keep'),('reset','keep'),('detector','keep')]:
            if not {new,old} <= by.keys(): continue
            left,right=by[new],by[old]
            assert left.index.equals(right.index) and left.actions.equals(right.actions)
            if match_ids is not None:
                left = left.reindex(match_ids,fill_value=0)
                right = right.reindex(match_ids,fill_value=0)
            ci = interval(right.nll_sum-left.nll_sum,left.actions)
            if ci is None: continue
            cov = interval(left.top3_sum-right.top3_sum,left.actions)
            rows.append(dict(zip(KEYS,key),new=new,old=old,**ci,top3=cov['value'],
                             top3_lo=cov['lo'],top3_hi=cov['hi']))
    return pd.DataFrame(rows)


def run(args):
    if args.start >= args.stop: raise ValueError('empty calendar range')
    fit = args.mode == 'fit'
    if fit and not (args.start < args.split < args.stop):
        raise ValueError('split must lie between start and exclusive stop')
    if fit and args.data.name.lower() not in ('sb_eng','wy_eng','england'):
        raise ValueError('fitting is limited to the English development calendar')
    if fit:
        dev_end = {'sb':'2016-02-01','wy':'2017-12-01'}[args.provider]
        if args.stop > dev_end: raise ValueError('development cutoff exceeded')
        frozen = {}
    else:
        frozen = json.loads(args.frozen.read_text())
        if (args.provider,args.marks) != (frozen['provider'],frozen['marks']):
            raise ValueError('frozen model and scoring input disagree')
        if args.start < frozen['stop']:
            raise ValueError('scoring period overlaps English model development')
    need_ticks = not fit and frozen.get('shift',{}).get('gate',False)
    f,s,regular = build(args.data,args.provider,args.marks,args.start,args.stop,ticks=need_ticks)
    game_ids = pd.read_parquet(args.data/'fixtures.parquet',filters=[
        ('date','>=',args.split if fit else args.start),('date','<',args.stop)]).match_id.sort_values()
    if fit:
        frozen = dict(provider=args.provider,marks=args.marks,start=args.start,split=args.split,stop=args.stop,
                      sub={v:fit_sub(g,args.split) for v,g in f.groupby('view')},
                      fit_games=int(f.match_id.nunique()),fit_subs=int((f.view=='coarse').sum()))
        if args.provider == 'sb':
            frozen['shift'] = fit_shift(s,args.split,game_ids) if len(s) else dict(strength=20,discount='keep',gate=False,reason='no labeled shifts')
            if frozen['shift']['gate']:
                _,_,ticks = build(args.data,args.provider,args.marks,args.start,args.stop,ticks=True)
                frozen['shift']['threshold'] = fit_online(ticks,args.split,frozen['shift'])
        dump(args.out,frozen)
        return
    output = score_sub(f,frozen['sub'])
    if len(s): output.extend(score_shift(s,frozen['shift']['strength']))
    args.out.mkdir(parents=True,exist_ok=True)
    if need_ticks:
        cfg=frozen['shift']
        di,rows = online(regular,cfg['threshold'],cfg['strength'],DISCOUNTS[cfg['discount']],rows=True)
        detail=di.groupby(['match_id','team','period']).agg(alarms=('alarms','sum'),detected=('detected','sum'),
                      truth=('truth','sum'),detected_delay_s=('delay','sum'),ticks=('t','size')).reset_index()
        detail.to_csv(args.out/'detector.csv',index=False)
        output.append(pd.DataFrame(rows))
        ntrue=int(detail.detected.sum())
        detect=dict(precision=ntrue/max(1,int(detail.alarms.sum())), recall=ntrue/max(1,int(detail.truth.sum())),
                    false_alerts_per_team_half=float((detail.alarms.sum()-ntrue)/len(detail)),
                    mean_delay_seconds=float(detail.detected_delay_s.sum()/ntrue) if ntrue else None)
    else:
        detect=None
    scores = pd.concat(output).groupby([*KEYS,'model','match_id'],as_index=False).sum(numeric_only=True)
    scores.to_csv(args.out/'per_match.csv',index=False)
    summary = scores.groupby([*KEYS,'model'],as_index=False).sum(numeric_only=True).drop(columns='match_id')
    summary = summary[summary.actions>0].copy()
    summary['nll']=summary.nll_sum/summary.actions
    summary['top3']=summary.top3_sum/summary.actions
    pairs = paired(scores,game_ids)
    pairs.to_csv(args.out/'paired.csv',index=False)
    cells = f[f.view=='coarse'].copy()
    cells['actions'] = cells.zones.map(len)
    cells['single'] = cells.batch_size == 1
    cells['multiple'] = cells.batch_size > 1
    cells['no_action'] = cells.actions == 0
    role_cells = cells.groupby(['match_id','strict_coverage','archive_coverage'],as_index=False).agg(
        subs=('entrant','size'),actions=('actions','sum'),cold_eligible=('cold','sum'),
        single=('single','sum'),multiple=('multiple','sum'),truncated=('truncated','sum'),zero_actions=('no_action','sum'))
    role_cells.to_csv(args.out/'coverage.csv',index=False)
    role_support = {}
    if args.provider == 'sb':
        for scope in ('both', 'out_only', 'in_only', 'neither'):
            for view in ('strict','archive'):
                hit = cells[cells[view+'_coverage'] == scope]
                role_support[view+'_'+scope] = dict(substitutions=len(hit), actions=int(hit.actions.sum()))
        common = cells[(cells.strict_coverage=='both') & (cells.archive_coverage=='both')]
        role_support['common_both'] = dict(substitutions=len(common),actions=int(common.actions.sum()))
    dump(args.out/'summary.json',dict(role_support=role_support,provider=args.provider,marks=args.marks,start=args.start,stop=args.stop,
                                     detector=detect,shift=frozen.get('shift'),metrics=summary.to_dict('records')))
    print(f'{args.provider} {args.marks} {args.start}..{args.stop}: {len(cells)} entries, {len(pairs)} paired estimates',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('fit','score'))
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--provider',required=True,choices=('wy','sb'))
    parser.add_argument('--marks',required=True,choices=('all','pass'))
    parser.add_argument('--start',required=True)
    parser.add_argument('--split')
    parser.add_argument('--stop',required=True)
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    run(parser.parse_args())

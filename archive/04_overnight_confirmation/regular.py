"""Fit and score regular-window forecasts, preserving the English calendar freeze."""
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import softmax

from regular_data import norm, windows

STUDY = Path(__file__).resolve().parents[1] / 'method_study'
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY.parent))
from association_replay import scale_to_gate
from gate_ablations import fit_control
from gate_lanes import gate_features, gate_prediction
from nonlinear_control import freeze_fit, logits, log_terms
from window_joint import top5_credit


SPLITS = {'wys': ('2017-10-01','2017-10-20','2017-11-01','2017-12-01'),
          'sb': ('2015-12-01','2015-12-20','2016-01-01','2016-02-01')}
PRIMARY_VIEW = {'wys': 'coarse', 'sb': 'strict'}


def design(w):
    width = max(1, max(map(len, w.histories)))
    h = np.zeros((len(w.ids), width, 3))
    for i, previous in enumerate(w.histories):
        if previous:
            h[i,:len(previous)] = previous
    return gate_features(w.prior,w.recent,h,w.roles)['lane_gate']


def lanes(nines):
    return nines.reshape(-1,3,3).sum(axis=1)


def forecasts(w, model):
    raw, names = design(w)
    p, r = lanes(w.prior), lanes(w.recent)
    def standardized(cfg):
        if cfg['features'] != names:
            raise ValueError('Gate feature set differs from fitted model')
        s = (raw - cfg['centers']) / cfg['scales']
        return np.concatenate([np.ones_like(s[...,:1]), s],axis=-1)
    gate, mlp = model['gate'], model['mlp']
    pred, _ = gate_prediction(np.asarray(gate['weights_with_intercept']), standardized(gate),p,r)
    offset, change = log_terms(p,r)
    mlp_lane = softmax(logits(np.asarray(mlp['weights']),standardized(mlp),offset,change)[0],axis=1)
    depth = (w.recent + 64*w.prior).reshape(-1,3,3)
    depth /= depth.sum(1,keepdims=True)
    def table(z, actor):
        return np.vstack([actor[:,None]*z, w.outside])
    probs = {'prematch_full':table(w.prior,w.pre_actor),'pregame':table(w.prior,w.actor),
             'single':table(norm(w.recent+20*w.prior),w.actor)}
    for name, lane in [('fixed',norm(r+10*p)),('mlp',mlp_lane),('gate',pred)]:
        probs[name] = table((depth*lane[:,None,:]).reshape(-1,9),w.actor)
    return probs


class Cells:
    """Stream cell records one batch at a time. A single legal position view per run."""
    def __init__(self, path):
        self.path = path
        self.writer = None
        self.frames = []

    def add(self,w,p):
        n = p.size
        ids = np.r_[w.ids,-1]
        self.frames.append(pd.DataFrame({'match_id':np.repeat(w.match_id,n),'date':w.day,'team_id':w.team,
            'cut':w.cut,'view':w.view,'player_id':np.repeat(ids,9),'zone':np.tile(np.arange(9),len(ids)),
            'prob':p.ravel(),'count':w.target.ravel().astype(int)}))
        if len(self.frames) >= 128:
            self.flush()

    def flush(self):
        if self.frames:
            batch = pa.Table.from_pandas(pd.concat(self.frames,ignore_index=True), preserve_index=False)
            if self.writer is None:
                self.writer = pq.ParquetWriter(self.path,batch.schema)
            self.writer.write_table(batch)
            self.frames.clear()

    def close(self):
        self.flush()
        if self.writer is None:
            raise ValueError('No forecasting windows in requested period')
        self.writer.close()


def fit(args):
    if args.data.name != {'wys':'wy_eng','sb':'sb_eng'}[args.source]:
        raise ValueError('Fit must use the matching prepared English league folder (wy_eng or sb_eng)')
    first,validation,cal,stop = SPLITS[args.source]
    primary = PRIMARY_VIEW[args.source]
    training = []
    hold = []
    for w in windows(args.data,args.mark,first,stop,[primary],args.source,audit=True):
        if w.day >= cal:
            hold.append(w)
        elif w.cut < 45:
            raw,names = design(w)
            training.append((raw,lanes(w.prior),lanes(w.recent),lanes(w.target[:-1]),np.repeat(w.day,len(w.ids))))
    if not training or not hold:
        raise ValueError('Both training and out-of-fit calibration windows are required')
    raw,p,r,y,day = [np.concatenate(v) for v in zip(*training)]
    earlier, later = day<validation, day>=validation
    if min(y[earlier].sum(),y[later].sum()) <= 0:
        raise ValueError('Empty English fit or validation labels')
    train = np.ones(len(raw),dtype=bool)
    _,gate = fit_control(raw,names,p,r,y,earlier,later,train,False)
    mlp,_ = freeze_fit(raw,names,p,r,y,earlier,later,train)
    cfg = dict(source=args.source,mark=args.mark,trained_view=primary,fit_start=first,
               select_start=validation,refit_stop=cal,calibration_stop=stop,gate=gate,mlp=mlp,
               fit_rows=len(raw),fit_named_actions=int(y.sum()),calibration_matches=len({w.match_id for w in hold}),
               cut_minutes=[15,30,60,75],lookback_seconds=900,action_embargo_seconds=2)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    cells = Cells(args.out.with_name(args.out.stem+'_windows.parquet'))
    for w in hold:
        cells.add(w,forecasts(w,cfg)['gate'])
    cells.close()
    args.out.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    print(f'{args.out}: {len(raw)} named rows for fitting; {len(hold)} untouched calibration windows',flush=True)


FAMILIES = [('pregame_matched','gate'),('pregame','gate'),('prematch_full','gate'),('single','fixed'),
            ('fixed','gate'),('mlp','gate'),('fixed_matched','gate'),('mlp_matched','gate')]


def summarize(matches, nboot):
    out = {}
    for (view,band), rows in matches.groupby(['view','band'],sort=True):
        totals = rows.groupby('model').sum(numeric_only=True)
        values = {m:{'events':int(row.events),'windows':int(row.windows),
                    'nll':row.nll_sum/row.events if row.events else None,
                    'attack_top5':row.attacking_hits/row.attacking_events if row.attacking_events else None,
                    'known_fine_share':row.fine_known/row.named_slots,
                    'common_fine_slots':int(row.common_fine_slots),'common_fine_events':int(row.common_fine_events),
                    'common_fine_nll':row.common_fine_nll_sum/row.common_fine_events if row.common_fine_events else None}
                  for m,row in totals.iterrows()}
        models = {m:v.sort_values('match_id').reset_index(drop=True) for m,v in rows.groupby('model')}
        idx = models['gate'].match_id
        weights = np.random.default_rng(123617).multinomial(len(idx),np.full(len(idx),1/len(idx)),nboot)
        contrasts = {}
        for a,b in FAMILIES:
            left,right = models[a],models[b]
            np.testing.assert_array_equal(left.match_id,right.match_id)
            for denom,measure,sign,label in [('events','nll_sum',1,'nll_gain'),
                    ('attacking_events','attacking_hits',-1,'attack_top5_gain'),('windows','attacking_hits',-1,'extra_hits_per_window'),
                                                                      ('common_fine_events','common_fine_nll_sum',1,'common_fine_nll_gain')]:
                np.testing.assert_array_equal(left[denom],right[denom])
                value = sign*(left[measure]-right[measure]).to_numpy()
                d = left[denom].to_numpy()
                div = weights @ d
                ci = np.quantile(((weights @ value)[div>0]/div[div>0]),[.025,.975]) if (div>0).any() else None
                contrasts.setdefault(b+'_over_'+a,{})[label] = {'gain':float(value.sum()/d.sum()) if d.sum() else None,
                                                        'ci95':ci.tolist() if ci is not None else None}
        out[view+'/'+band] = dict(matches=len(idx),models=values,contrast=contrasts)
    return out


def score(args):
    cfg = json.loads(args.model.read_text())
    if cfg['mark'] != args.mark:
        raise ValueError('Fit/scoring action definitions differ')
    primary = PRIMARY_VIEW[args.source]
    views = [primary,'archive','coarse'] if args.source=='sb' else [primary]
    args.out.mkdir(parents=True,exist_ok=True)
    cells = Cells(args.out/'regular_windows.parquet')
    scores = []
    audit_max = 0.
    for w in windows(args.data,args.mark,args.start,args.stop,views,args.source,audit=True):
        probs = forecasts(w,cfg)
        for name in ('pregame','fixed','mlp'):
            proj, audit = scale_to_gate(probs[name][None],probs['gate'][None])
            audit_max = max(audit_max,max(v for k,v in audit.items() if k!='iterations'))
            probs[name+'_matched'] = proj[0]
        if w.view == primary:
            cells.add(w,probs['gate'])
        for name,p in probs.items():
            if not (np.all(p>0) and abs(p.sum()-1)<1e-10):
                raise ValueError(f'Invalid normalized {name} forecast')
            attack = top5_credit(p[:-1,6:]) @ w.target[:-1,6:].ravel()
            scores.append((w.match_id,w.day,w.view,w.cut,name,1,int(w.target.sum()),
                       float(-(w.target*np.log(p)).sum()),int(w.target[:,6:].sum()),float(attack),w.fine_count,len(w.ids),int(w.common_fine.sum()),
                       int(w.target[:-1][w.common_fine].sum()),float(-(w.target[:-1][w.common_fine]*np.log(p[:-1][w.common_fine])).sum())))
    cells.close()
    cols = ['match_id','date','view','cut','model','windows','events','nll_sum','attacking_events','attacking_hits','fine_known','named_slots','common_fine_slots','common_fine_events','common_fine_nll_sum']
    rows = pd.DataFrame(scores,columns=cols)
    base = ['match_id','date','view','model']
    per_cut = rows.groupby(base+['cut'],as_index=False).sum(numeric_only=True)
    per_cut.to_csv(args.out/'regular_match_cut.csv',index=False)
    rows['band'] = np.where(rows.cut < 45,'early','late')
    matches = rows.drop(columns='cut').groupby(base+['band'],as_index=False).sum(numeric_only=True)
    matches.to_csv(args.out/'regular_match.csv',index=False)
    out = dict(source=args.source, mark=args.mark, trained_source=cfg['source'], out_of_fit=args.start>=cfg['refit_stop'],
               start=args.start,stop=args.stop,primary_view=primary,primary_band='early',bootstrap_unit='match',
               bootstrap_draws=args.bootstrap,bootstrap_interval='pointwise percentile',max_ipf_error=audit_max,
               prefix_audit='Inputs equal after deletion of future actions/position announcements, and censoring future roster moves at each cutoff.',
               results=summarize(matches,args.bootstrap))
    (args.out/'regular_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(f'{args.out}: {matches.match_id.nunique()} matches scored; primary gate vs matched pregame: '+
          str(out['results'][primary+'/early']['contrast']['gate_over_pregame_matched']),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode',required=True)
    for name in ('fit','score'):
        sub = modes.add_parser(name)
        sub.add_argument('--data',type=Path,required=True)
        sub.add_argument('--source',choices=['wys','sb'],required=True)
        sub.add_argument('--mark',choices=['all','pass'],required=True)
        sub.add_argument('--out',type=Path,required=True)
        if name=='score':
            sub.add_argument('--model',type=Path,required=True)
            sub.add_argument('--start',required=True)
            sub.add_argument('--stop',required=True)
            sub.add_argument('--bootstrap',type=int,default=5000)
    args = parser.parse_args()
    (fit if args.mode=='fit' else score)(args)


if __name__ == '__main__':
    main()

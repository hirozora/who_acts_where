"""Fit fresh window forecasts M0–M6 and perform both IPF comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parent
LEAGUES = {'wys': ('eng','fra','ger','ita','esp'), 'sb': ('eng','fra','ita','esp')}
PREFIX = {'wys':'wy','wy':'wy','sb':'sb'}
PENALTY = (0.0001,0.001,0.01,0.1)
AXIS_GRID = ((5.,32.),(10.,64.),(20.,64.),(20.,128.))
MODEL_NAMES = ('M0','M1','M2','M3','M4','M5','M6','M1_fine','M5_fine','M1_liveMargins','M5_staticMargins')
FEATURES = ['log_count','log_games','log_prior_count','prior_centre','prior_asymmetry','prior_depth','centre_shift','wing_shift','depth_shift','central_sd','contrast_sd','defender','goalkeeper','forward','central_lane','prior_lane','lane_shift','lane_sd']

def load_panel(path):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def take(p, idx):
    return {k:v[idx] for k,v in p.items()}

def folder(source,league):
    return ROOT/'data'/f'{PREFIX[source]}_{league}'

def config(source):
    name = 'wys' if source == 'wy' else source
    return json.loads((ROOT/'models'/f'core_{name}.json').read_text())

def calibration_masks(p,league):
    split = p['split'].astype(str)
    date = p['date'].astype(str)
    days = np.unique(date[split=='cal'])
    # Calendar groups are indivisible. The last third of calibration dates selects settings.
    boundary = days[max(1,len(days)*2//3)] if len(days)>=2 else '9999'
    return (split=='cal')&(date<boundary), (split=='cal')&(date>=boundary), split=='dev'

def normalize(x,axis=-1):
    x = np.asarray(x,dtype=np.float64)
    s = x.sum(axis=axis,keepdims=True)
    return x / np.maximum(s,1e-100)

def prepared(p,fine=False):
    mask=p['active'].astype(bool)
    prior=np.asarray(p['fine_prior' if fine else 'pregame'],float)
    # Neutral values on padded rows keep the conditional calculations well-defined.
    prior=normalize(np.maximum(prior,1e-12))
    r=np.asarray(p['recent'],float)
    return mask,prior,r

def training_columns(p, fine=False):
    mask,prior,recent=prepared(p,fine)
    nine=prior.reshape(*prior.shape[:-1],3,3)
    now=recent.reshape(nine.shape)
    a,b=nine.sum(-2),now.sum(-2)
    n=b.sum(-1,keepdims=True)
    live=(b+2*a)/(n+2)
    depth=nine.sum(-1)@np.arange(3.)
    live_depth=(now.sum(-1)@np.arange(3.)+2*depth)/(n[...,0]+2)
    role=p['roles']
    sd=np.asarray(p['lane_sds'])
    contrast_sd=np.asarray(p['lane_sd'])
    common=np.stack([np.log1p(n[...,0]),np.log1p(p['prior_games']),np.log1p(p['history_counts'].sum(-1)),a[...,1],
                     np.abs(a[...,0]-a[...,2]),depth,np.abs(live[...,1]-a[...,1]),
                     np.abs((live[...,0]-live[...,2])-(a[...,0]-a[...,2])),np.abs(live_depth-depth),
                     sd[...,1],contrast_sd,role==2,role==1,role==4],axis=-1)
    central=np.broadcast_to([0.,1.,0.],a.shape)
    specific=np.stack([central,a,live-a,sd],axis=-1)
    x=np.concatenate([np.broadcast_to(common[...,None,:],(*a.shape,common.shape[-1])),specific],axis=-1)
    return x,a,b

def transform(x,mean,scale):
    return np.concatenate([np.ones_like(x[...,:1]),(x-mean)/scale],axis=-1)

def lane_model(x,a,b,w,kind):
    n=b.sum(-1,keepdims=True)
    if kind=='gate':
        t=np.tanh((x@w)/5)
        k=10*np.exp(5*t)
        raw=(b+k*a)/(n+k)
        return np.log(raw), (1-t*t)*k/(n+k)*(a/raw-1)
    fixed=(b+10*a)/(n+10)
    d=x.shape[-1]
    hidden=np.tanh(x@w[d:-8].reshape(d,8))
    change=np.log(fixed/a)
    return np.log(fixed)+change*(x@w[:d]+hidden@w[-8:]),(change,hidden)

def fit_lane(x,a,b,y,kind,penalty):
    d=x.shape[-1]
    if kind=='gate':
        start=np.zeros(d)
        reg=np.r_[0.,np.ones(d-1)]
    else:
        start=np.r_[np.zeros(d),np.random.default_rng(20261202).normal(0,.2,d*8),np.zeros(8)]
        reg=np.ones_like(start)
        reg[0]=0
        reg[d:d+8]=0
    def value(w):
        score,aux=lane_model(x,a,b,w,kind)
        lp=score-logsumexp(score,axis=1,keepdims=True)
        residual=(np.exp(lp)*y.sum(1,keepdims=True)-y)/y.sum()
        if kind=='gate':
            grad=np.einsum('nz,nzd->d',residual*aux,x)
        else:
            change,h=aux
            u=residual*change
            grad=np.r_[np.einsum('nz,nzd->d',u,x),
                       (x.reshape(-1,d).T@((u[...,None]*(1-h*h)*w[-8:]).reshape(-1,8))).ravel(),
                       np.einsum('nz,nzh->h',u,h)]
        return -(y*lp).sum()/y.sum()+.5*penalty*np.dot(reg*w,w),grad+penalty*reg*w
    ans=minimize(value,start,jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-10})
    if not ans.success and ans.status!=1:
        raise RuntimeError(ans.message)
    return ans.x, str(ans.message)

def fit_flexible(p,tr,va,kind):
    x,a,b=training_columns(p)
    y=p['y'].reshape(*a.shape[:-1],3,3).sum(-2)
    valid=p['active'].astype(bool).copy()
    valid[:,-1]=False
    def arrays(rows,mean=None,std=None):
        keep=rows[:,None]&valid
        raw=x[keep]
        if mean is None:
            mean=raw.reshape(-1,raw.shape[-1]).mean(0)
            std=raw.reshape(-1,raw.shape[-1]).std(0)
            std=np.where(std>1e-8,std,1.)
        return transform(raw,mean,std),a[keep],b[keep],y[keep],mean,std
    xt,at,bt,yt,mu,sd=arrays(tr)
    xv,av,bv,yv,_,_=arrays(va,mu,sd)
    trials=[]
    for alpha in PENALTY:
        w,_=fit_lane(xt,at,bt,yt,kind,alpha)
        score,_=lane_model(xv,av,bv,w,kind)
        trials.append(float(-(yv*(score-logsumexp(score,axis=1,keepdims=True))).sum()/yv.sum()))
    alpha=PENALTY[int(np.argmin(trials))]
    x0,a0,b0,y0,mu,sd=arrays(tr|va)
    w,msg=fit_lane(x0,a0,b0,y0,kind,alpha)
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist(),penalty=alpha,validation=trials,optimizer=msg)

def live_actor(p,cfg,mask):
    hist=p['history_counts'].sum(-1)
    hr=p['role_counts'].sum(-1)
    role=(hr+1)/(p['role_minutes']+2)
    pre=(hist+180*role)/(p['minutes']+180)
    strength=cfg['actor_strength']
    exposure=np.asarray(p['recent_exposure'],float)
    rate=(p['recent'].sum(-1)+strength*pre)/(exposure+strength)
    base=normalize(p['base_share'])
    named=mask.copy()
    named[:,-1]=False
    mass=base[:,-1:]
    live=normalize(named*base*(rate/np.maximum(pre,1e-12)))*(1-mass)
    live[:,-1]=mass[:,0]
    return normalize(p['role_share']),base,live,normalize(np.maximum(p['pregame'][:,-1],1e-12))

def ipf(table,anchor,tol=1e-10):
    """Scale named cells to the anchor's named margins, fixing its OTHER row exactly."""
    ans=np.asarray(table,dtype=float).copy()
    ans[:,-1]=anchor[:,-1]
    x=ans[:,:-1]
    r=anchor[:,:-1].sum(-1,keepdims=True)
    c=anchor[:,:-1].sum(-2,keepdims=True)
    for i in range(300):
        x*=r/np.maximum(x.sum(-1,keepdims=True),1e-100)
        x*=c/np.maximum(x.sum(-2,keepdims=True),1e-100)
        if np.max(np.abs(x.sum(-1,keepdims=True)-r))<tol:
            break
    else:
        raise ValueError('IPF row residual above tolerance')
    if not np.allclose(ans.sum(1),anchor.sum(1),rtol=0,atol=tol):
        raise ValueError('IPF column residual above tolerance')
    return ans

def predict(p,cfg,only=None):
    need=set(MODEL_NAMES if only is None else only)
    if need-set(MODEL_NAMES):
        raise ValueError(f'Unknown models {need-set(MODEL_NAMES)}')
    names=set(need)
    if need & {'M1_liveMargins','M5_staticMargins'}:
        names.update(['M1','M5'])
    mask,prior,recent=prepared(p)
    role,pre,live,outside=live_actor(p,cfg,mask)
    out={}
    def joint(actor,z):
        table=actor[...,None]*z
        table[:,-1]=actor[:,-1,None]*outside
        return table
    if 'M0' in names:
        out['M0']=joint(role,normalize(np.maximum(p['role_prior'],1e-12)))
    if 'M1' in names: out['M1']=joint(pre,prior)
    if 'M2' in names:
        a=(recent+.5)*mask[...,None]
        out['M2']=a/a.sum((1,2),keepdims=True)
    if 'M3' in names: out['M3']=joint(live,normalize(recent+cfg['single']*prior))
    if 'M1_fine' in names: out['M1_fine']=joint(pre,prepared(p,True)[1])
    for fine in [False,True]:
        models=({'M5_fine'} if fine else {'M4','M5','M6'}) & names
        if not models: continue
        q=prepared(p,True)[1] if fine else prior
        ax,depth=cfg['axis']
        shape=(*q.shape[:-1],3,3)
        depth_prob=normalize((recent+depth*q).reshape(shape),axis=-2)
        a=q.reshape(shape).sum(-2)
        b=recent.reshape(shape).sum(-2)
        for model in sorted(models):
            if model=='M4':
                lane=normalize(b+ax*a)
            else:
                kind='mlp' if model=='M6' else 'gate'
                settings=cfg[kind]
                x,_,_=training_columns(p,fine)
                score,_=lane_model(transform(x,settings['mean'],settings['scale']),a,b,np.asarray(settings['weights']),kind)
                lane=softmax(score,axis=-1)
            out[model]=joint(live,(depth_prob*lane[...,None,:]).reshape(q.shape))
    for nm,source,anchor in [('M1_liveMargins','M1','M5'),('M5_staticMargins','M5','M1')]:
        if nm in need: out[nm]=ipf(out[source],out[anchor])
    for key in need:
        value=out[key]
        if not np.isfinite(value).all() or (value[mask]<=0).any() or not np.allclose(value.sum((1,2)),1):
            raise ValueError(f'invalid forecast for {key}')
    return {k:out[k] for k in MODEL_NAMES if k in need}

def nll(p,y):
    p=np.asarray(p,dtype=np.float64)
    return -(np.log(np.maximum(p,1e-100))*y).sum()/y.sum()

def hit_credit(p,y,mask):
    """Expected true count for five named cells with uniformly split boundary ties."""
    prob=np.where(mask,p,-np.inf).reshape(len(p),-1)
    target=y.reshape(len(p),-1)
    threshold=np.partition(prob,-5,axis=1)[:,-5,None]
    above=prob>threshold
    equal=(prob==threshold)&np.isfinite(prob)
    fraction=np.minimum(1.,(5-above.sum(1))/np.maximum(1,equal.sum(1)))
    return (target*(above+equal*fraction[:,None])).sum(1)

def score_rows(panel,predictions,league):
    y=panel['y']
    mask=panel['active'].copy().astype(bool)
    mask[:,-1]=False
    frames=[]
    for model,table in predictions.items():
        table=np.asarray(table,dtype=np.float64)
        if table.shape!=y.shape:
            raise ValueError(f'{model}: prediction/target dimensions differ')
        if np.any((y>0)&(table<=0)) or np.any(table[~panel['active'].astype(bool)]!=0):
            raise ValueError(f'{model}: forecast misses observed mass or includes padding')
        m=table.sum(-1)
        by_actor=-(y.sum(-1)*np.log(np.maximum(m,1e-100))).sum(1)
        loss=-(y*np.log(np.maximum(table,1e-100))).sum((1,2))
        if not np.isfinite(loss).all() or not np.isfinite(by_actor).all():
            raise ValueError(f'{model}: non-finite NLL')
        full=hit_credit(table,y,mask[...,None])
        attack=hit_credit(table[:,:,6:],y[:,:,6:],mask[...,None])
        events=y.sum((1,2))
        frames.append(pd.DataFrame(dict(match_id=panel['match_id'],league=league,date=panel['date'],
            team_id=panel['team_id'],cut=panel['minute'],model=model,events=events,joint=loss,actor=by_actor,
            zone=loss-by_actor,windows=np.ones(len(y),dtype=int),nonempty=(events>0).astype(int),
            window_nll=np.divide(loss,events,out=np.zeros(len(y)),where=events>0),full_hits=full,
            attack_hits=attack,attack_events=y[:,:,6:].sum((1,2)),other_events=y[:,-1].sum(1))))
    return pd.concat(frames,ignore_index=True)

def fit(source):
    p=load_panel(folder(source,'eng')/'panel.npz')
    tr,va,dev=calibration_masks(p,'eng')
    if not tr.any() or not va.any() or not dev.any():
        raise ValueError('Empty calibration segment or development score period')
    v=take(p,va)
    c={'actor_strength':15.,'single':20.,'axis':(10.,64.)}
    trials={}
    # Conditional choices factorize except the shared actor update, selected first.
    for key,grid,model in [('actor_strength',(8.,15.,30.,60.),'M3'),('single',(5.,10.,20.,40.),'M3'),
                           ('axis',AXIS_GRID,'M4')]:
        scores=[]
        for item in grid:
            c[key]=item
            scores.append(float(nll(predict(v,c,[model])[model],v['y'])))
        c[key]=grid[int(np.argmin(scores))]
        trials[key]={'grid':grid,'validation_joint_nll':scores}
    for kind in ('gate','mlp'):
        print(f'Fitting {source} {kind}',flush=True)
        c[kind]=fit_flexible(p,tr,va,kind)
    c.update(source=source,features=FEATURES,scalar_trials=trials,
             train_ids=sorted(map(int,np.unique(p['match_id'][tr]))),
             validation_ids=sorted(map(int,np.unique(p['match_id'][va]))),
             last_cal_date=str(max(p['date'][tr|va])))
    (ROOT/'models').mkdir(exist_ok=True)
    (ROOT/'models'/f'core_{source}.json').write_text(json.dumps(c,allow_nan=False,indent=2)+'\n')

def score(source,stage):
    if stage=='confirm' and not (ROOT/'FROZEN.json').is_file():
        raise ValueError('Confirmation requires a frozen protocol.')
    cfg=config(source)
    dst=ROOT/'results'/stage/source
    dst.mkdir(parents=True,exist_ok=True)
    frames=[]
    for league in LEAGUES[source] if stage=='confirm' else (('eng','fra','ger') if source=='wys' else ('eng',)):
        p=load_panel(folder(source,league)/'panel.npz')
        idx=np.flatnonzero(p['split']==stage)
        if not len(idx): raise ValueError(f'Empty {stage} block in {league}')
        out={k:[] for k in ['M1','M5','M1_fine','M5_fine']}
        for group in np.array_split(idx,max(1,(len(idx)+255)//256)):
            batch=take(p,group)
            predictions=predict(batch,cfg)
            frames.append(score_rows(batch,predictions,league))
            for k in out: out[k].append(predictions[k])
        np.savez_compressed(dst/f'core_probs_{league}.npz',index=idx,**{k:np.concatenate(v) for k,v in out.items()})
    table=pd.concat(frames,ignore_index=True)
    table.to_parquet(dst/'core_windows.parquet',index=False)
    print(f'{source} {stage}: {len(table)} model-windows, {table.match_id.nunique()} matches',flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['fit','dev','confirm'])
    cli.add_argument('source',choices=['wys','sb'])
    args=cli.parse_args()
    if args.action=='fit':
        fit(args.source)
    else:
        score(args.source,args.action)

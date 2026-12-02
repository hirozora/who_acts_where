"""Predeclared diagnostics for the full study. All fitted constants come from this study's panel."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom
from scipy.linalg import eigh_tridiagonal

ROOT = Path(__file__).resolve().parent
def fit_nb(x,y):
    """Log-linear mean with an NB2 dispersion fitted by likelihood."""
    def objective(parameters):
        size=np.exp(parameters[-1])
        mean=np.exp(x@parameters[:-1])
        return -nbinom.logpmf(y,size,size/(size+mean)).mean()
    fit=minimize(objective,[np.log(y.mean()),0.,0.,0.,3.],
                 bounds=[(-10,10)]*4+[(-4,10)],method='L-BFGS-B')
    assert fit.success,fit.message
    return fit.x[:-1],float(np.exp(fit.x[-1]))


def limits(mean, size, q, rho):
    """NB thinning conditional on Q; integrate Q~Beta by normalized Jacobi quadrature."""
    plain=nbinom.ppf([.1,.9],size,size/(size+mean*q)).astype(int)
    if rho==0: return plain,plain
    k=(1-rho)/rho
    a,b=k*(1-q)-1,k*q-1
    s=a+b
    r=np.arange(1,32,dtype=float)
    diag=np.r_[(b-a)/(s+2),((b-a)*s)/((2*r+s)*(2*r+s+2))]
    n=r[1:]
    off=np.r_[4*(a+1)*(b+1)/((s+2)**2*(s+3)),
              4*n*(n+a)*(n+b)*(n+s)/((2*n+s)**2*((2*n+s)**2-1))]
    nodes,basis=eigh_tridiagonal(diag,np.sqrt(off))
    qj=(nodes+1)/2
    prob=size/(size+mean*qj)
    w=basis[0]**2
    upper=int(nbinom.ppf(.90001,size,size/(size+mean)))
    support=np.arange(upper+1)
    cdf=nbinom.cdf(support[:,None],size,prob)@w
    return plain,np.searchsorted(cdf,[.1,.9])


STRENGTH = (2.,5.,10.,20.,40.,80.,160.,320.)
WEIGHTS = (0.,.05,.15,.35,.65)


def norm(a):
    a=np.asarray(a,dtype=float)
    total = a.sum(axis=-1, keepdims=True)
    return np.divide(a,total,out=np.zeros_like(a,dtype=float),where=total>0)


def loss(p,y):
    p=np.asarray(p,dtype=float)
    if np.any((p<=0)&(y>0)) or not np.isfinite(p).all():
        raise ValueError("Missing positive support for an observed event")
    return -(y*np.log(np.maximum(p,1e-300))).sum(-1)


def conditional(joint):
    return norm(joint), joint.sum(-1)


def update(base, counts, strength):
    return norm(strength*base + counts)


def side_base(base,rest,theta):
    lanes=base.reshape(*base.shape[:-1],3,3).sum(-2)
    observed=rest.reshape(*rest.shape[:-1],3,3).sum(-2)
    lane=observed.argmax(-1)
    coverage=observed.sum(-1)>=5
    differs=lane!=lanes.argmax(-1)
    shift=np.take(np.asarray(theta),differs.astype(int))*coverage
    adjustment=np.exp(shift[...,None]*(lane[...,None]==np.arange(3)))
    return norm((base.reshape(*base.shape[:-1],3,3)*adjustment[...,None,:]).reshape(base.shape))


class Records:
    """Paired sums on the same observed support. Windows keep both teams in the same match cluster."""
    def __init__(self,match,league):
        self.match=np.asarray(match)
        self.league=league
        self.frames=[]

    def add(self, exp, stratum, name, ref, metric, model_sum, ref_sum, n, higher=False):
        a,b,n = [np.asarray(v,dtype=float).reshape(len(self.match),-1).sum(1) for v in (model_sum,ref_sum,n)]
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(n).all()
        df=pd.DataFrame(dict(match_id=self.match,model_sum=a,reference_sum=b,events=n))
        df=df.groupby('match_id',as_index=False).sum()
        df['gain_sum'] = df.model_sum-df.reference_sum if higher else df.reference_sum-df.model_sum
        df['league']=self.league
        df['experiment']=exp
        df['stratum']=stratum
        df['model']=name
        df['reference']=ref
        df['metric']=metric
        self.frames.append(df)

    def nll(self, exp, stratum, name, ref, p, p0, y, mask=None, metric='conditional_nll'):
        mask=1. if mask is None else mask
        self.add(exp,stratum,name,ref,metric,loss(p,y)*mask,loss(p0,y)*mask,y.sum(-1)*mask)

    def write(self, path):
        frame=pd.concat(self.frames,ignore_index=True)
        keys=['league','match_id','experiment','stratum','model','reference','metric']
        if frame.duplicated(keys).any():
            raise ValueError("Duplicate diagnostic contrast")
        path.parent.mkdir(exist_ok=True,parents=True)
        frame[keys+['model_sum','reference_sum','gain_sum','events']].to_csv(path,index=False)


def allocation(y, mean, rho):
    """Exact log probabilities at fixed integer total; coordinate means may be zero for masked slots."""
    y,mean=y.reshape(len(y),-1),mean.reshape(len(y),-1)
    n=y.sum(1)
    mult=loss(mean,y)-gammaln(n+1)+gammaln(y+1).sum(1)
    if rho==0:
        return mult
    k=(1-rho)/rho
    alpha=k*mean
    valid=y>0
    term=np.zeros_like(alpha)
    term[valid]=gammaln(alpha[valid]+y[valid])-gammaln(alpha[valid])
    return gammaln(k+n)-gammaln(k)-term.sum(1)-gammaln(n+1)+gammaln(y+1).sum(1)


def volume_x(cuts,recent):
    return np.c_[np.ones(len(cuts)), np.asarray(cuts)>45,
                 np.isin(cuts,[30,75]), np.log1p(recent.sum((1,2)))]


def fit_d10(cuts, recent, y, p):
    n=y.sum((1,2))
    b,size=fit_nb(volume_x(cuts,recent),n)
    f=lambda rho: allocation(y,p,rho).mean()
    opt=minimize_scalar(f,method='bounded',bounds=(0.,.6))
    assert opt.success
    rho=min((0.,float(opt.x),.6),key=f)
    return {'beta':b.tolist(),'size':float(size),'rho':rho}


def d10(records, cfg, cuts, recent, y, p, named_mask):
    mu=np.exp(volume_x(cuts,recent)@cfg['beta'])
    size,rho=cfg['size'],cfg['rho']
    n=y.sum((1,2))
    v=-nbinom.logpmf(n,size,size/(size+mu))
    m0=v+allocation(y,p,0.)
    m1=v+allocation(y,p,rho)
    named=(p*named_mask[...,None]).reshape(len(p),-1)
    listed=np.argsort(-named,axis=1,kind='stable')[:,:5]
    q=np.take_along_axis(named,listed,axis=1).sum(1)
    actual=np.take_along_axis(y.reshape(len(y),-1),listed,axis=1).sum(1)
    assert np.all((q>0)&(q<1))
    bands=np.stack([np.stack(limits(m,size,qi,rho)) for m,qi in zip(mu,q)])
    for stratum,sel in [('all',np.ones(len(y),bool)),('early',np.asarray(cuts)<45),('late',np.asarray(cuts)>45)]:
        records.add('D10',stratum,'NB_DM','NB_mult','joint_count_nll',m1*sel,m0*sel,sel)
        lo,hi=bands[:,:,0],bands[:,:,1]
        width=hi-lo
        cover=(actual[:,None]>=lo)&(actual[:,None]<=hi)
        interval=width+10*(np.maximum(lo-actual[:,None],0)+np.maximum(actual[:,None]-hi,0))
        for metric,data,higher in [('coverage80',cover,True),('width80',width,False),('interval_score80',interval,False)]:
            records.add('D10',stratum,'NB_DM','NB_mult',metric,data[:,1]*sel,data[:,0]*sel,sel,higher)


def shot_mu(base,actor,rate,mu):
    return np.maximum(1e-8, np.sum(base*rate,axis=-1)*actor*mu[:,None])


def fit_auxiliary(pre,live,rest,recent,y,valid,rest_exposure,pre_actor,y_actor):
    """Tune only nuisance diagnostics in the English fit/validation block."""
    def pick(candidates,fn):
        return min(candidates,key=fn)
    goal=y*valid[...,None]
    side_objective=lambda b: loss(side_base(pre,rest,b),goal).sum()
    fit=minimize(side_objective,[.2,.8],bounds=[(-2.,4.)]*2,method='L-BFGS-B')
    if not fit.success: raise ValueError(fit.message)
    sb=side_base(pre,rest,fit.x)
    ks=pick(STRENGTH,lambda k: loss(update(sb,recent,k),goal).sum())
    rest_strength=pick(STRENGTH,lambda k: loss(update(live,rest,k),goal).sum())
    def oracle_vol(k):
        # Estimate activity in unobserved intervals per exposed minute, shrink ratios to actor prior.
        raw_rate=(rest.sum(-1)+k*pre_actor)/(rest_exposure+10.)
        return norm(np.where(valid,raw_rate,0.))
    rr=pick(STRENGTH,lambda k: loss(oracle_vol(k),y_actor).sum())
    return dict(side_theta=fit.x.tolist(),side_strength=float(ks),rest_strength=float(rest_strength),
                oracle_actor_k=float(rr))


def peer_prediction(base, live, x, roles, active, wgt):
    """Transfer other same-role occupants' lane evidence while preserving candidate-specific priors."""
    peers=(roles[:,:,None]==roles[:,None,:])&active[:,None,:]&active[:,:,None]
    peers &= ~np.eye(roles.shape[1],dtype=bool)
    recent_lanes=x.reshape(*x.shape[:-1],3,3).sum(-2)
    base_lanes=base.reshape(*x.shape[:-1],3,3).sum(-2)
    peer_count=peers@recent_lanes
    peer_expected=peers@(recent_lanes.sum(-1,keepdims=True)*base_lanes)
    relative=(peer_count+2)/(peer_expected+2)
    return norm((live.reshape(*live.shape[:-1],3,3)*relative[...,None,:]**wgt).reshape(live.shape))

import core


def read_tables(folder,stop):
    fixtures=pd.read_parquet(folder/'fixtures.parquet',filters=[('date','<=',stop)]).sort_values(['date','match_id'])
    ids=fixtures.match_id.tolist()
    filt=[('match_id','in',ids)]
    acts=pd.read_parquet(folder/'actions.parquet',filters=filt)
    roster=pd.read_parquet(folder/'roster.parquet',filters=filt)
    subs=pd.read_parquet(folder/'subs.parquet',filters=filt)
    return fixtures,acts,roster,subs


def absolute(period,sec):
    return 2700*(np.asarray(period)-1)+np.asarray(sec)


def possession_seconds(ev):
    """Time proxied from consecutive same-team events in a half; cap unobserved gaps at ten seconds."""
    pe,t,team=ev.period.to_numpy(),ev.sec.to_numpy(),ev.team_id.to_numpy()
    known=(pe[1:]==pe[:-1]) & (team[1:]==team[:-1])
    elapsed=np.clip(np.diff(t),0.,10.)
    return {tid:float(elapsed[known & (team[:-1]==tid)].sum()) for tid in np.unique(team)}


class Raw:
    """Per-query count views of observable prefixes and explicitly labelled non-causal references."""
    def __init__(self,folder,p,cuts=None):
        self.p=p
        f,a,r,s=read_tables(folder,max(p['date']))
        a=a[a.primary].sort_values(['match_id','period','sec','seq'],kind='stable')
        self.rosters={key:value for key,value in r.groupby(['match_id','team_id'],sort=False)}
        self.subs={key:value for key,value in s.groupby(['match_id','team_id'],sort=False)}
        games=dict(tuple(a.groupby('match_id',sort=False)))
        group={}
        for key,g in a.groupby(['match_id','team_id'],sort=False):
            group[key]=(g.player_id.to_numpy(),g.z.to_numpy(int),g.period.to_numpy(int),
                        g.sec.to_numpy(),g.mark.eq('shot').to_numpy())
        self.events=group
        self.idx=[]
        self.practical=[]
        self.top3=[]
        self.shot_rate=np.zeros_like(p['pregame'],dtype=float)
        self.rest_exposure=np.zeros_like(p['exposure'],dtype=float)
        self.recent_start=np.zeros_like(p['exposure'],dtype=float)
        self.spans=[]
        by_match=defaultdict(list)
        for i,k in enumerate(zip(p['match_id'],p['team_id'],p['minute'])):
            by_match[k[0]].append(i)
            pid,z,pe,t,shot=group[k[:2]]
            slots={pid:j for j,pid in enumerate(p['players'][i]) if pid>0}
            ix=np.fromiter((slots.get(x,11) for x in pid),dtype=int,count=len(pid))
            self.idx.append(ix*9+z)
            # Regulation exposure bounds used for altered prefix lengths or data-delivery delays.
            ro=self.rosters[k[:2]]
            periods=1 if k[2]<45 else 2
            sec=(k[2]-45*(periods-1))*60
            starts=absolute(ro.start_period,ro.start_sec)
            ends=absolute(ro.end_period,ro.end_sec)
            excluded_a=k[2]*60-900
            excluded_b=k[2]*60+900
            duration=np.maximum(0,np.minimum(ends,5400)-np.minimum(np.maximum(starts,0),5400))
            overlap=np.maximum(0,np.minimum(ends,excluded_b)-np.maximum(starts,excluded_a))
            rest=np.maximum(0,duration-overlap)/60
            spans=[]
            for row,start,end,n in zip(ro.itertuples(),starts,ends,rest):
                j=slots.get(row.player_id)
                if j is None: continue
                self.rest_exposure[i,j]+=n
                local_start=max(0.,start-(periods-1)*2700) if row.start_period==periods else (0. if row.start_period<periods else float('inf'))
                local_end=end-(periods-1)*2700 if row.end_period==periods else (float('inf') if row.end_period>periods else 0.)
                spans.append((j,local_start,local_end))
            self.spans.append(spans)
            su=self.subs.get(k[:2])
            clean=su is None or not ((su.period==periods)&(su.sec>=sec-900)&(su.sec<sec)).any()
            self.practical.append(clean)
        self.practical=np.asarray(self.practical)
        self.top3=np.zeros(len(p['minute']),bool)
        rates=defaultdict(lambda:np.zeros((2,9)))
        seconds=defaultdict(lambda:np.zeros(2))
        for day,df in f.groupby('date',sort=True):
            ordered=sorted(seconds,key=lambda team:(-seconds[team][0]/max(1.,seconds[team][1]),team))
            high=set(ordered[:3])
            for mid in df.match_id:
                for j in by_match[mid]:
                    team=p['team_id'][j]
                    self.top3[j]=team in high
                    for slot,(pid,role) in enumerate(zip(p['players'][j],p['roles'][j])):
                        if pid<=0: continue
                        count,shots=rates['r',role]
                        rp=(shots+.5)/(count+20)
                        count,shots=rates['p',team,pid]
                        self.shot_rate[j,slot]=(shots+40*rp)/(count+40)
            for mid in df.match_id:
                g=games[mid]
                times=possession_seconds(g)
                for team,sec in times.items():
                    seconds[team]+=[sec,sum(times.values())]
                for team,gg in g.groupby('team_id',sort=False):
                    roster=self.rosters[mid,team]
                    roles=dict(zip(roster.player_id,roster.role))
                    for pid,v in gg.groupby('player_id',sort=False):
                        z=v.z.to_numpy(int)
                        n=np.bincount(z,minlength=9)
                        y=np.bincount(z[v.mark.eq('shot').to_numpy()],minlength=9)
                        role={'GK':1,'DF':2,'MD':3,'FW':4,'UNK':0}.get(roles.get(pid),0)
                        for key in [('r',role),('p',team,pid)]:
                            rates[key][0]+=n
                            rates[key][1]+=y
        self.cache={}

    def tally(self,kind,minutes=15,lag=2):
        key=kind,minutes,lag
        if key in self.cache:return self.cache[key]
        p=self.p
        a=np.zeros_like(p['y'],dtype=np.float32)
        for i,(mid,team,minute) in enumerate(zip(p['match_id'],p['team_id'],p['minute'])):
            pid,z,pe,t,shot=self.events[mid,team]
            period=1 if minute<45 else 2
            sec=(minute-45*(period-1))*60
            if kind=='rest':
                keep=(pe!=period)|(t<sec-900)|(t>=sec+900)
            elif kind=='future_shots':
                keep=(pe==period)&(t>=sec)&(t<sec+900)&shot
            elif kind=='extra':
                keep=(period==2)&(pe==1)&(t>=2700)
            elif kind in ('prefix','shots','weighted'):
                keep=(pe==period)&(t>=sec-minutes*60)&(t<sec-lag)
                # In the main panel, previous 15-minute chunks have the same terminal embargo.
                
                if kind=='shots':keep &=shot
            else:raise ValueError(kind)
            weights=2**(-(sec-t[keep])/300) if kind=='weighted' else None
            a[i]=np.bincount(self.idx[i][keep],weights=weights,minlength=108).reshape(12,9)
        self.cache[key]=a
        return a

    def changed(self,minutes=15,lag=2):
        p=self.p
        c=(np.asarray(p['minute'])%45)*60
        r=self.tally('prefix',minutes,lag)
        exp=np.zeros_like(p['recent_exposure'])
        for i,spans in enumerate(self.spans):
            for j,start,end in spans:
                exp[i,j]+=max(0.,min(c[i]-lag,end)-max(c[i]-minutes*60,start))/60.
        return dict(p,recent=r,recent_exposure=exp)


def format_zone(p,y):
    return p.reshape(*y.shape[:-1],3,3)


def add_gain(records,exp,stratum,label,base,live,y,mask=None):
    m=1. if mask is None else mask
    bz,ba=conditional(base)
    lz,la=conditional(live)
    n=y.sum(-1)
    records.nll(exp,stratum,label,'M1',live.reshape(len(y),-1),base.reshape(len(y),-1),
                (y*m[...,None]).reshape(len(y),-1) if isinstance(m,np.ndarray) and m.ndim==2 else y.reshape(len(y),-1),metric='joint_nll')
    records.nll(exp,stratum,label,'M1',lz,bz,y,mask=m)
    records.add(exp,stratum,label,'M1','actor_nll',-n*np.log(np.maximum(la,1e-300))*m,
                -n*np.log(np.maximum(ba,1e-300))*m,n*m)


def fit_diagnostics(panel,raw,cfg):
    base=core.predict(panel,cfg,['M1','M5'])
    pre,pa=conditional(base['M1'])
    live,act=conditional(base['M5'])
    valid=panel['players']>0
    y=panel['y']
    aux=fit_auxiliary(pre,live,raw.tally('rest'),panel['recent'],y,valid,raw.rest_exposure,
                      norm(pa*valid),y.sum(-1)*valid)
    grid=(0.,.1,.25,.5,.75,1.)
    peer=lambda a:peer_prediction(pre,live,panel['recent'],panel['roles'],valid,a)
    aux['peer_exponent']=min(grid,key=lambda a:loss(peer(a),y*valid[...,None]).sum())
    aux['D10']=fit_d10(panel['minute'],panel['recent'],y,base['M5'])
    return aux


def add_d4(o,p,raw,cfg):
    y=p['y']
    cut=np.isin(p['minute'],[30,75])
    for length in (2,5,10,15,30):
        alt=raw.changed(length)
        model=core.predict(alt,cfg,['M1','M5'])
        a=norm(model['M1']).reshape(len(y),12,3,3)
        b=norm(model['M5']).reshape(len(y),12,3,3)
        yl=y.reshape(len(y),12,3,3)
        la,lb=a.sum(-2),b.sum(-2)
        aa,bb=norm(a.swapaxes(-2,-1)),norm(b.swapaxes(-2,-1))
        obs=alt['recent'].sum(-1)
        masks={'all':np.ones_like(obs,bool)}
        masks.update({k:p['roles']==v for k,v in [('GK',1),('DF',2),('MD',3),('FW',4)]})
        masks.update({'seen0':obs==0,'seen1_4':(obs>=1)&(obs<=4),'seen5_9':(obs>=5)&(obs<=9),'seen10plus':obs>=10})
        for label,mask in masks.items():
            keep=mask&cut[:,None]&(p['players']>0)
            for c in (30,75):
                m=keep&(p['minute']==c)[:,None]
                key=f'cut{c}_prefix{length}_{label}'
                o.nll('D4',key,'M5','M1',lb,la,yl.sum(-2),m,'lateral_nll')
                o.nll('D4',key,'M5','M1',bb,aa,yl.swapaxes(-2,-1),m[...,None],'depth_given_lane_nll')


def analyse(p,raw,cfg,aux,source,league):
    f=core.predict(p,cfg,['M1','M5','M1_fine','M5_fine'])
    m1,m5=f['M1'],f['M5']
    pre,pa=conditional(m1)
    live,act=conditional(m5)
    valid=p['players']>0
    y=p['y']
    rest=raw.tally('rest')
    o=Records(p['match_id'],league)
    add_gain(o,'D3','all','M5',m1,m5,y)
    orac=update(live,rest,aux['rest_strength'])
    o.nll('D3','named','noncausal_rest','M5',orac,live,y,valid)
    other_rate=(rest.sum(-1)+aux['oracle_actor_k']*norm(pa*valid))/(raw.rest_exposure+10)
    ar=norm(other_rate*valid)
    o.nll('D3','named','noncausal_rest','M5',ar,norm(act*valid),y.sum(-1)*valid,metric='actor_nll')
    add_d4(o,p,raw,cfg)
    if source=='wy':
        side=side_base(pre,rest,aux['side_theta'])
        withside=update(side,p['recent'],aux['side_strength'])
        o.nll('D5a','all_named','noncausal_side','M1',side,pre,y,valid)
        o.nll('D5a','all_named','noncausal_side_plus_prefix','noncausal_side',withside,side,y,valid)
        known=valid&(rest.sum(-1)>=5)
        o.nll('D5a','observed_side','noncausal_side_plus_prefix','noncausal_side',withside,side,y,known)
    else:
        for group,mask in [('all_named',valid),('known_starter',valid&(p['position']>0)),('unknown_fine',valid&(p['position']==0))]:
            o.nll('D5b',group,'M5_fine','M1_fine',norm(f['M5_fine']),norm(f['M1_fine']),y,mask)
            o.nll('D5b',group,'M1_fine','M1',norm(f['M1_fine']),pre,y,mask)
            o.nll('D5b',group,'M5','M1',live,pre,y,mask)
    d10(o,aux['D10'],p['minute'],p['recent'],y,m5,valid)

    for k,mask in [('omit_top3_possession',~raw.top3),('early',p['minute']<45),('late',p['minute']>=45)]:
        add_gain(o,'D12',k,'M5',m1,m5,y*np.asarray(mask)[:,None,None])
    for v,label in [(1,'GK'),(2,'DF'),(3,'MD'),(4,'FW')]:
        add_gain(o,'D12',label,'M5',m1,m5,y*(p['roles']==v)[...,None])
    d=y.sum((1,2))
    denom=np.maximum(d,1)
    o.add('D12','windows_equal','M5','M1','window_mean_nll',
          loss(m5,y).sum(1)/denom,loss(m1,y).sum(1)/denom,d>0)
    peer=peer_prediction(pre,live,p['recent'],p['roles'],valid,aux['peer_exponent'])
    o.nll('D13','steady_prefix_no_swap','M5_peer','M5',peer,live,y,valid&raw.practical[:,None])
    fixed_peer=peer_prediction(pre,live,p['recent'],p['roles'],valid,.25)
    o.nll('D13','steady_prefix_no_swap','M5_peer_fixed_025','M5',fixed_peer,live,y,valid&raw.practical[:,None])
    alt=dict(p,recent=raw.tally('weighted'))
    rec=norm(core.predict(alt,cfg,['M5'])['M5'])
    o.nll('D13','half_life_5min','recent_weighted','M5',rec,live,y,valid)
    cfgv=aux['D10']
    mu=np.exp(volume_x(p['minute'],p['recent'])@cfgv['beta'])
    obs=raw.tally('future_shots').sum(-1)
    base=shot_mu(pre,act,raw.shot_rate,mu);full=shot_mu(live,act,raw.shot_rate,mu)
    def lograte_v(lam):
        return lam-obs*np.log(lam)+gammaln(obs+1)
    o.add('D13','named','live_zones','pregame_zones','player_window_shot_poisson_nll',
          lograte_v(full)*valid,lograte_v(base)*valid,valid)
    def logany(lam):
        return np.where(obs>0,-np.log(-np.expm1(-lam)),lam)
    o.add('D13','named','live_zones','pregame_zones','player_window_any_shot_nll',
          logany(full)*valid,logany(base)*valid,valid)
    return o


def alternative_roster(roster,substitutions,game_events,method):
    """Replay linked substitution batches on alternate clocks. Preserve independent card and injury spells."""
    out=roster.copy()
    if substitutions.empty:return out
    keys={col:out[col].to_numpy(copy=True) for col in ['start_period','start_sec','end_period','end_sec']}
    out=out.reset_index(drop=True)
    event=game_events.sort_values(['period','sec','seq'],kind='stable')
    actor_groups={k:(g.period.to_numpy(),g.sec.to_numpy()) for k,g in event.groupby(['team_id','player_id'])}
    def pair(what,idx):return (keys[f'{what}_period'][idx],keys[f'{what}_sec'][idx])
    for r in substitutions.sort_values(['period','sec','seq']).itertuples():
        real=(r.period,r.sec)
        a=out[(out.team_id==r.team_id)&(out.player_id==r.entrant)&(out.start_period==r.period)&(out.start_sec==r.sec)]
        b=out[(out.team_id==r.team_id)&(out.player_id==r.outgoing)&(out.end_period==r.period)&(out.end_sec==r.sec)]
        if len(a)>1 or len(b)>1:raise ValueError((r,'multiple substitution spells'))
        if len(a)!=1:continue
        i=a.index[0]
        finish=(a.end_period.iloc[0],a.end_sec.iloc[0])
        if method=='minute':
            value=(r.period,np.floor(r.sec/60)*60)
            # Wyscout on-minute is delivered one complete minute before its nominal cutoff.
            if r.seq<0:
                minute=r.minute
                value=(1 if minute<45 else 2,(minute%45 if minute<90 else minute-45)*60)
        elif method=='first_observation':
            pe,t=actor_groups.get((r.team_id,r.entrant),(np.empty(0,int),np.empty(0)))
            # In Wyscout, a genuine touch may be stamped within the published substitution minute.
            earliest=real if r.seq>=0 else (r.period,max(0.,r.sec-60))
            mask=((pe>earliest[0])|((pe==earliest[0])&(t>=earliest[1])))&((pe<finish[0])|((pe==finish[0])&(t<finish[1])))
            inds=np.flatnonzero(mask)
            value=(int(pe[inds[0]]),float(t[inds[0]])) if len(inds) else finish
        else:raise ValueError(method)
        if len(b):
            old=b.index[0]
            value=max(value,pair('start',old))
        value=min(value,finish)
        keys['start_period'][i],keys['start_sec'][i]=value
        if len(b):
            keys['end_period'][old],keys['end_sec'][old]=value
    for k,v in keys.items():out[k]=v
    # Zero-length spells can arise naturally when a substitute is replaced without a qualifying touch.
    zero=(out.start_period==out.end_period)&(out.start_sec==out.end_sec)
    return out.loc[~zero].copy()


def alternate_panels(p, folder):
    """Rebuild candidate slots, observed histories, and OTHER targets under each delivery policy."""
    import panels
    rest,act,rost,sub=read_tables(folder,max(p['date']))
    ids=rest.match_id.tolist()
    hal=pd.read_parquet(folder/'halves.parquet',filters=[('match_id','in',ids)])
    ax={k:v for k,v in act[act.primary].groupby('match_id',sort=False)}
    rr={k:v for k,v in rost.groupby('match_id',sort=False)}
    hh={k:v for k,v in hal.groupby('match_id',sort=False)}
    ss={k:v for k,v in sub.groupby('match_id',sort=False)}
    empty=sub.iloc[:0]
    idx={(g,t,c):i for i,(g,t,c) in enumerate(zip(p['match_id'],p['team_id'],p['minute']))}
    methods=['lag0','lag10','lag60','roster_minute','roster_first_observation','no_1H_added']
    # Histograms used in pre-match profiles can also change when stoppage is excluded.
    h_normal=panels.History()
    h_noextra=panels.History()
    # Output only scoring-relevant fields, in canonical panel order.
    fields=['players','active','roles','position','history_counts','role_counts','minutes','role_minutes',
            'recent_exposure','base_share','role_share','recent','pregame','role_prior','fine_prior','prior_games',
            'lane_sd','lane_sds','central_sd','y']
    out={m:{q:np.array(p[q],copy=True) for q in fields} for m in methods}
    for day,fxs in rest.groupby('date',sort=True):
        daily,others,dry,dry_others=[],[],[],[]
        for fx in fxs.itertuples():
            mid=fx.match_id
            a=ax[mid]
            r=rr[mid]
            regular=panels.Game(fx,a,r,hh[mid])
            # Preserve actual period boundaries: removal of events changes evidence, not elapsed match clock.
            reduced=panels.Game(fx,a[(a.period!=1)|(a.sec<2700)],r,hh[mid])
            daily.extend(regular.records())
            dry.extend(reduced.records())
            is_score=(mid,fx.home_id,15) in idx
            changed={}
            if is_score:
                for label in methods[3:5]:
                    alt=alternative_roster(r,ss.get(mid,empty),a,label.removeprefix('roster_'))
                    changed[label]=panels.Game(fx,a,alt,hh[mid])
            for c in (15,30,60,75):
                for team in regular.teams:
                    base=panels.window(regular,h_normal,team,c)
                    y=base['y'];others.append((team,c,np.r_[y[-1],y.sum()]))
                    alt=panels.window(reduced,h_noextra,team,c)
                    dy=alt['y'];dry_others.append((team,c,np.r_[dy[-1],dy.sum()]))
                    if not is_score:continue
                    i=idx[mid,team,c]
                    np.testing.assert_array_equal(y,p['y'][i])
                    for lab in methods:
                        if lab=='no_1H_added':
                            w=alt
                        elif lab.startswith('roster'):
                            w=panels.window(changed[lab],h_normal,team,c)
                        else:
                            w=panels.window(regular,h_normal,team,c,lag=int(lab[3:]))
                        if not np.isclose(w['y'].sum(),y.sum()):raise ValueError((mid,c,lab,'outcome lost'))
                        for field in fields:out[lab][field][i]=w[field]
        h_normal.update(daily,others)
        h_noextra.update(dry,dry_others)
    # Past matches are fully observed under roster-clock sensitivities. Only current announcement/identity changes.
    return {lab:dict(p,**arrays) for lab,arrays in out.items()}


def d12_alt(o,p,folder,cfg):
    full=dict(alternate_panels(p,folder),lag2=p)
    if folder.name.startswith('sb_'):
        carry=core.load_panel(folder/'panel_carry.npz')
        lookup={key:i for i,key in enumerate(zip(carry['match_id'],carry['team_id'],carry['minute']))}
        ix=[lookup[key] for key in zip(p['match_id'],p['team_id'],p['minute'])]
        include=core.take(carry,ix)
        np.testing.assert_array_equal(include['players'],p['players'])
        assert include['y'].sum()>p['y'].sum()
        full['with_carry']=include
    for label,q in full.items():
        pred=core.predict(q,cfg,['M1','M5'])
        add_gain(o,'D12',label,'M5',pred['M1'],pred['M5'],q['y'])
        if label.startswith('roster'):
            different=(q['players']!=p['players']).any(1)
            add_gain(o,'D12',label+'_changed_slots','M5',pred['M1'],pred['M5'],q['y']*different[:,None,None])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['fit','score'])
    p.add_argument('--source',choices=['wy','sb'],required=True)
    p.add_argument('--league',required=True)
    p.add_argument('--stage',choices=['dev','confirm'],default='dev')
    args=p.parse_args()
    source,league=args.source,args.league
    if args.mode=='fit' and (league!='eng' or args.stage!='dev'):
        raise ValueError('Only English calibration fits are allowed')
    src='wys' if source=='wy' else 'sb'
    folder=core.folder(source,league)
    arrays=core.load_panel(folder/'panel.npz')
    tr,va,dev=core.calibration_masks(arrays,league)
    mask=tr|va if args.mode=='fit' else arrays['split']==args.stage
    if not mask.any():raise ValueError('Empty split')
    rows=core.take(arrays,mask)
    cfg=core.config(source)
    raw=Raw(folder,rows)
    model=ROOT/'models'/f'diagnostics_{src}.json'
    if args.mode=='fit':
        v=fit_diagnostics(rows,raw,cfg)
        v['source']=source
        v['train_matches']=int(len(np.unique(rows['match_id'])))
        model.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    else:
        v=json.loads(model.read_text())
        o=analyse(rows,raw,cfg,v,source,league)
        d12_alt(o,rows,folder,cfg)
        path=ROOT/'results'/args.stage/src/league/'diagnostics_matches.csv'
        o.write(path)
        print(path,flush=True)


if __name__=='__main__': main()

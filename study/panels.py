"""Issue team-window forecasts on the competition clock with strictly earlier-date profiles."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
import pandas as pd

from data_pipeline import ROOT, ACTIONS

MINUTES = (15,30,60,75)
ZERO = np.zeros(9)
ROLES = {'UNK':0, 'GK':1, 'DF':2, 'MD':3, 'FW':4}
MARK_CODE = {s:i for i,s in enumerate(ACTIONS)}


def norm(v):
    return v / v.sum(axis=-1,keepdims=True)


class History:
    def __init__(self):
        self.personal=defaultdict(lambda:np.zeros(9))
        self.club=defaultdict(lambda:np.zeros(9))
        self.role=defaultdict(lambda:np.zeros(9))
        self.fine=defaultdict(lambda:np.zeros(9))
        self.minutes=Counter()
        self.club_minutes=Counter()
        self.role_minutes=Counter()
        self.lanes=defaultdict(list)
        self.games=Counter()
        self.other=defaultdict(lambda:np.zeros(10))
        self.global_other=defaultdict(lambda:np.zeros(10))

    def update(self,records,others):
        for team,pid,r,pos,counts,exposure in records:
            key=team,pid
            self.personal[key]+=counts
            self.club[team,r]+=counts
            self.role[r]+=counts
            if pos: self.fine[pos]+=counts
            self.minutes[key]+=exposure
            self.club_minutes[team,r]+=exposure
            self.role_minutes[r]+=exposure
            self.games[key]+=1
            if counts.sum(): self.lanes[key].append(counts.reshape(3,3).sum(0)/counts.sum())
        for team,m,c in others:
            self.other[team,m]+=c
            self.global_other[m]+=c


class Game:
    def __init__(self,fx,actions,roster,halves):
        self.fx=fx
        self.ends=dict(zip(halves.period,np.maximum(2700.,halves.end_sec)))
        e=actions.sort_values(['period','sec','seq'],kind='stable')
        self.team=e.team_id.to_numpy()
        self.pid=e.player_id.to_numpy()
        self.period=e.period.to_numpy()
        self.sec=e.sec.to_numpy()
        self.t=self.clock(self.period,self.sec)
        self.z=e.z.to_numpy(dtype=int)
        self.mark=e.mark.map(MARK_CODE).to_numpy(dtype=int)
        self.r=roster
        self.teams=(fx.home_id,fx.away_id)
        self.spells={}
        self.by_team={}
        for team,g in roster.groupby('team_id'):
            self.by_team[team]=[]
            for pid,h in g.groupby('player_id'):
                origin=h.sort_values(['start_period','start_sec']).iloc[0]
                start=self.clock(h.start_period,h.start_sec)
                end=self.clock(h.end_period,h.end_sec)
                k=(team,pid)
                self.spells[k]=(start,end,ROLES[origin.role],int(origin.position))
                self.by_team[team].append(pid)

    def clock(self,p,s):
        p,s=np.asarray(p),np.asarray(s)
        return s+np.where(p==1,0.,np.where(p==2,self.ends[1],self.ends[1]+self.ends[2]))

    def records(self):
        out=[]
        for (team,pid),(start,end,role,pos) in self.spells.items():
            c=np.bincount(self.z[(self.team==team)&(self.pid==pid)],minlength=9)
            exposure=np.maximum(0.,end-start).sum()/60.
            out.append((team,pid,role,pos,c,exposure))
        return out


def exposure(start,end,left,right):
    return float(np.maximum(0.,np.minimum(right,end)-np.maximum(left,start)).sum()/60.)


def window(game,hist,team,minute,lag=2.,prefix_minutes=None,include_added=True):
    period=1 if minute<45 else 2
    sec=float((minute-(period-1)*45)*60)
    t=game.clock(period,sec).item()
    delivered=t-lag
    own=game.team==team
    past=(game.t<delivered) & ((game.period<period)|((game.period==period)&(game.sec<sec-lag)))
    if not include_added: past&=game.sec<2700
    if prefix_minutes is not None: past&=game.t>=t-60*prefix_minutes
    current=past & (game.period==period) & (game.sec>=sec-900)
    future=own & (game.period==period) & (game.sec>=sec) & (game.sec<sec+900)
    eligible=[]
    for pid in game.by_team[team]:
        start,end,_,_=game.spells[team,pid]
        if np.any(((start<delivered)|(start==0.)) & (end>=delivered)):
            eligible.append(pid)
    eligible=sorted(eligible)
    if len(eligible)>11: raise ValueError((game.fx.match_id,team,minute,'eligible',eligible))
    named=len(eligible)
    players=np.zeros(12,dtype='int32')
    players[:named],players[-1]=eligible,-1
    roles=np.zeros(12,dtype='int8')
    pos=np.zeros(12,dtype='int8')
    active=np.zeros(12,dtype=bool)
    active[:named],active[-1]=True,True
    count,rc,pg,rp,fp=[np.zeros((12,9)) for _ in range(5)]
    minutes,rminutes,ng,exp,rexp,sd,csd,rate,rrate=[np.zeros(12) for _ in range(9)]
    sds=np.zeros((12,3))
    pg[:]=rp[:]=fp[:]=1/9
    for i,pid in enumerate(eligible):
        start,end,r,fpos=game.spells[team,pid]
        key=team,pid
        count[i],rc[i]=hist.personal[key],hist.club[team,r]
        gprior=norm(hist.role[r]+1.)
        rp[i]=norm(rc[i]+30*gprior)
        pg[i]=norm(count[i]+30*rp[i])
        fp[i]=norm(pg[i]*norm(hist.fine[fpos]+30*gprior)/gprior) if fpos else pg[i]
        roles[i],pos[i]=r,fpos
        minutes[i],rminutes[i]=hist.minutes[key],hist.club_minutes[team,r]
        ng[i]=hist.games[key]
        exp[i]=exposure(start,end,0.,delivered)
        rexp[i]=exposure(start,end,t-900,delivered)
        lanes=np.asarray(hist.lanes[key])
        if len(lanes)>1:
            sds[i]=lanes.std(axis=0)
            csd[i]=sds[i,1]
            sd[i]=(lanes[:,2]-lanes[:,0]).std()
        poprate=(hist.role[r].sum()+1)/(hist.role_minutes[r]+2)
        rrate[i]=(rc[i].sum()+180*poprate)/(rminutes[i]+180)
        rate[i]=(count[i].sum()+90*rrate[i])/(minutes[i]+90)
    glob=hist.global_other[minute]
    local=hist.other[team,minute]
    glob_mass=(glob[:9].sum()+1)/(glob[9]+2)
    omass=(local[:9].sum()+500*glob_mass)/(local[9]+500)
    count[-1]=rc[-1]=local[:9]
    pg[-1]=rp[-1]=fp[-1]=norm(local[:9]+30*norm(glob[:9]+1))
    for a in (rate,rrate):
        a[:-1]=(1-omass)*a[:-1]/a[:-1].sum()
        a[-1]=omass
    idx=np.full(len(game.z),11,dtype='int8')
    for s,pid in enumerate(eligible):
        idx[own & (game.pid==pid)]=s
    def counts(mask):
        return np.bincount(idx[mask].astype('int32')*9+game.z[mask],minlength=108).reshape(12,9)
    y=counts(future)
    seen,recent=counts(own&past),counts(own&current)
    legacy=past & ((game.period<period)|((game.sec%900)<900-lag))
    last=np.flatnonzero(past)[-32:]
    mark,z,side,player=[np.full(32,-1,dtype='int8') for _ in range(4)]
    age=np.full(32,-1.,dtype='float32')
    if len(last):
        take=slice(-len(last),None)
        mark[take],z[take],side[take],player[take],age[take]=game.mark[last],game.z[last],own[last],idx[last],t-game.t[last]
    return dict(match_id=game.fx.match_id,team_id=team,date=game.fx.date,split=game.fx.split,minute=minute,
                players=players,roles=roles,position=pos,active=active,pregame=pg,role_prior=rp,fine_prior=fp,
                base_share=rate,role_share=rrate,exposure=exp,recent_exposure=rexp,minutes=minutes,
                role_minutes=rminutes,prior_games=ng,lane_sd=sd,central_sd=csd,lane_sds=sds,
                history_counts=count,role_counts=rc,seen=seen,recent=recent,seen_legacy=counts(own&legacy),
                y=y,seq_mark=mark,seq_zone=z,seq_team=side,seq_player=player,seq_age=age)


def packed(rows):
    arr={}
    for k in rows[0]:
        a=np.asarray([r[k] for r in rows])
        if np.issubdtype(a.dtype,np.floating): a=a.astype('float32')
        arr[k]=a
    return arr


def run(provider,league,with_carry=False):
    path=ROOT/'data'/f'{provider}_{league}'
    data={}
    for name in ('actions','roster','halves'):
        df=pd.read_parquet(path/f'{name}.parquet')
        if name=='actions' and not with_carry: df=df[df.primary]
        data[name]=dict(tuple(df.groupby('match_id',sort=False)))
    fixtures=pd.read_parquet(path/'fixtures.parquet')
    hist=History()
    all_rows=[]
    for day,fixtures_today in fixtures.groupby('date',sort=True):
        daily_hist=[]
        daily_out=[]
        for fx in fixtures_today.itertuples():
            g=Game(fx,*(data[key][fx.match_id] for key in ('actions','roster','halves')))
            daily_hist.extend(g.records())
            for m in MINUTES:
                for team in g.teams:
                    r=window(g,hist,team,m)
                    y=r['y']
                    daily_out.append((team,m,np.r_[y[-1],y.sum()]))
                    all_rows.append(r)
        hist.update(daily_hist,daily_out)
    arr=packed(all_rows)
    out=path/('panel_carry.npz' if with_carry else 'panel.npz')
    with out.with_suffix('.npz.part').open('wb') as f: np.savez_compressed(f,**arr)
    out.with_suffix('.npz.part').replace(out)
    n=len(arr['y'])
    assert n==len(fixtures)*8 and np.allclose(arr['base_share'].sum(1),1.)
    assert np.all(arr['y'][~arr['active']]==0)
    print(out,n,{k:int((fixtures.split==k).sum()) for k in fixtures.split.unique()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('provider',choices=['wy','sb'])
    p.add_argument('league')
    p.add_argument('--with-carry',action='store_true')
    args=p.parse_args()
    run(args.provider,args.league,args.with_carry)

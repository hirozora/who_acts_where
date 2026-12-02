"""D11(a,b): actor identification and simulated annotation errors using on-pitch candidates.

At each recorded event the actor is hidden. The observed team, time, and origin are
given. Four 15-minute forecasts per team are replayed against the ensuing events.
Player centroids and 6x6 histograms use earlier dates and the delivered prefix only.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
import core
from sequence_models import halves, source_dirs

ROOT=Path(__file__).resolve().parent
METHODS=("pregame9","live9","pregame36","live36","pregame_centroid","live_centroid")
PARENT=3*(np.arange(36)//6//2)+(np.arange(36)%6//2)
CENTRES=np.array([[(z//3+.5)*100/3,(z%3+.5)*100/3] for z in range(9)])
BINS=256
SEED=91204
REPS=5000


def six(x,y):
    return 6*np.minimum(5,(np.asarray(x)*6/100).astype(int))+np.minimum(5,(np.asarray(y)*6/100).astype(int))


def stats(g):
    data={}
    for (team,player),r in g.groupby(["team_id","player_id"],sort=False):
        data[(int(team),int(player))]=np.r_[np.bincount(six(r.x,r.y),minlength=36),r.x.sum(),r.y.sum()]
    return data


def combine(state,delta):
    for key,v in delta.items():
        if key in state:
            state[key]+=v
        else:
            state[key]=v.copy()


def minus_two(g,half,cut):
    return g[(g.period<half)|((g.period==half)&(g.sec<cut-2))]


def representations(roster,team,slots,tables,prior,live):
    ids=np.array(sorted(roster),int)
    if len(ids)<2:
        raise ValueError("Too few active team players")
    stat=np.stack([prior.get((team,i),np.zeros(38)) for i in ids])
    cur=np.stack([live.get((team,i),np.zeros(38)) for i in ids])
    n=stat[:,:36].sum(1)
    m=cur[:,:36].sum(1)
    joints=[]
    slots=np.array([slots.get(i,11) for i in ids])
    outsider=slots==11
    for table in tables:
        j=table[slots].copy()
        if outsider.any():
            weights=(n[outsider]+30)/(n[outsider]+30).sum()
            j[outsider]=weights[:,None]*table[11]
        joints.append(j)
    zprior=joints[0]/joints[0].sum(1,keepdims=True).clip(1e-20)
    center=(stat[:,36:]+3*zprior@CENTRES)/(n[:,None]+3)
    center_now=(cur[:,36:]+3*center)/(m[:,None]+3)
    hist=(stat[:,:36]+1.).astype(float)
    for z in range(9):
        idx=PARENT==z
        hist[:,idx]/=hist[:,idx].sum(1,keepdims=True)
    curr=cur[:,:36]+4*hist
    for z in range(9):
        idx=PARENT==z
        curr[:,idx]/=curr[:,idx].sum(1,keepdims=True)
    return ids,joints,hist,curr,center,center_now


def actor_scores(setup,g):
    ids,joint,fine,fine_now,center,center_now=setup
    zone=g.z.to_numpy(int)
    grid=six(g.x,g.y)
    if not np.array_equal(PARENT[grid],zone):
        raise ValueError("6x6 parent disagrees with 3x3 event zone")
    xy=g[["x","y"]].to_numpy(float)
    raw=[joint[0][:,zone].T,joint[1][:,zone].T,
         (joint[0][:,zone]*fine[:,grid]).T,(joint[1][:,zone]*fine_now[:,grid]).T]
    probs=[r/r.sum(1,keepdims=True) for r in raw]
    for c in (center,center_now):
        d2=((xy[:,None,:]-c[None,:,:])**2).sum(-1)
        probs.append(softmax(-d2/(2*18**2),axis=1))
    return probs


def credit(probs,index):
    best=probs==probs.max(axis=1,keepdims=True)
    rr=np.arange(len(index))
    return best[rr,index]/best.sum(1)


def corruption(rng,index,roles):
    n=len(index)
    u=rng.random(n)
    # The reported prevalence is exactly the realized sample Bernoulli fraction.
    positives=u<.05
    out={}
    for kind in ("teammate","same_role"):
        if kind=="teammate":
            alt=rng.integers(0,len(roles)-1,n)
            alt+=alt>=index
            eligible=np.ones(n,bool)
        else:
            alt=index.copy()
            eligible=np.zeros(n,bool)
            for role in np.unique(roles):
                slots=np.flatnonzero(roles==role)
                take=np.flatnonzero(roles[index]==role)
                if len(slots)>1:
                    pick=rng.integers(0,len(slots)-1,len(take))
                    pick+=pick>=np.searchsorted(slots,index[take])
                    alt[take]=slots[pick]
                    eligible[take]=True
        out[kind]=(np.where(positives,alt,index),positives,eligible)
    return out


def assess_segment(setup,g,roles,state,counts,rng):
    ids=setup[0]
    legal=g.player_id.isin(ids).to_numpy()
    counts["out_of_roster"]+=int((~legal).sum())
    g=g[legal]
    if g.empty:
        return
    true=np.searchsorted(ids,g.player_id.to_numpy(int))
    rows=np.arange(len(g));role=roles[true]
    labels=corruption(rng,true,roles)
    for name,q in zip(METHODS,actor_scores(setup,g)):
        same=(roles[None,:]==role[:,None])
        restricted=q*same
        restricted/=restricted.sum(1,keepdims=True)
        m=state[name]
        for group,p in (("all",q),("known_role",restricted)):
            m[group]["n"]+=len(g)
            m[group]["nll"]-=np.log(p[rows,true].clip(1e-30)).sum()
            m[group]["correct"]+=credit(p,true).sum()
        for kind,(reported,positive,eligible) in labels.items():
            # Rank by posterior improbability. Quantization (1/16 nat) is fixed before scoring.
            risk=(-np.log(q[rows,reported].clip(1e-30))*16).astype(int).clip(0,BINS-1)
            for idx,present in enumerate((~positive,positive)):
                m[kind][idx]+=np.bincount(risk[eligible&present],minlength=BINS)


def clock_gate(p,sec):
    # Order a pair (period, local seconds) without mixing stoppage time and half-time.
    return np.asarray(p)*1e5+np.asarray(sec)


def process_league(source,league,path,stage):
    fixtures=pd.read_parquet(path/"fixtures.parquet").sort_values(["date","match_id"])
    if stage=="dev":
        fixtures=fixtures[fixtures.split!="confirm"]
    mids=fixtures.match_id.tolist()
    actions=pd.read_parquet(path/"actions.parquet",filters=[("match_id","in",mids),("primary","==",True)])
    rframe=pd.read_parquet(path/"roster.parquet",filters=[("match_id","in",mids)])
    rframe["start"]=clock_gate(rframe.start_period,rframe.start_sec)
    rframe["stop"]=clock_gate(rframe.end_period,rframe.end_sec)
    rosters={k:r for k,r in rframe.groupby(["match_id","team_id"],sort=False)}
    acts={mid:a for mid,a in actions.groupby("match_id",sort=False)}
    panel=core.load_panel(path/"panel.npz")
    dst=ROOT/"results"/stage/source
    with np.load(dst/f"core_probs_{league}.npz") as stored:
        panel=core.take(panel,stored["index"])
        tables=[stored[name].copy() for name in ("M1","M5")]
    if not np.all(panel["split"]==stage):
        raise ValueError("Downstream and window score different splits")
    index=defaultdict(list)
    for j,mid in enumerate(panel["match_id"]):
        index[mid].append(j)
    historic={}
    id_rows=[];qc_rows=[];audit=[]
    for _,games in fixtures.groupby("date",sort=True):
        day={}
        for match in games.itertuples(index=False):
            mid=match.match_id
            all_events=acts[mid].sort_values(["period","sec","seq"])
            combine(day,stats(all_events))
            if mid not in index:
                continue
            state={name:{"all":defaultdict(float),"known_role":defaultdict(float),
                         "teammate":np.zeros((2,BINS),int),"same_role":np.zeros((2,BINS),int)}
                   for name in METHODS}
            counts=defaultdict(int)
            for j in index[mid]:
                team=int(panel["team_id"][j]);h,cut=halves(panel["minute"][j])
                ev=all_events[(all_events.team_id==team)]
                fut=ev[(ev.period==h)&(ev.sec>=cut)&(ev.sec<cut+900)]
                if fut.empty:
                    continue
                counts["eligible_events"]+=len(fut)
                live=stats(minus_two(ev,h,cut))
                slots={int(pid):i for i,pid in enumerate(panel["players"][j]) if pid>0}
                rr=rosters[(mid,team)]
                tt=clock_gate(h,fut.sec)-2
                # An announced change is usable strictly after its delivery.
                breaks=np.unique(np.r_[rr.start,rr.stop])
                label=np.searchsorted(breaks,tt,side="left")
                rng=np.random.default_rng(np.random.SeedSequence([SEED,int(mid),team,int(cut)]))
                for l in np.unique(label):
                    use=label==l
                    qtime=tt.to_numpy()[np.flatnonzero(use)[0]] if isinstance(tt,pd.Series) else tt[np.flatnonzero(use)[0]]
                    now=rr[(rr.start<qtime)&(rr.stop>=qtime)].drop_duplicates("player_id")
                    if len(now)<2:
                        counts["missing_roster"]+=int(use.sum())
                        continue
                    role_map=dict(zip(now.player_id,now.role))
                    setup=representations(role_map,team,slots,[t[j] for t in tables],historic,live)
                    roles=np.array([role_map[i] for i in setup[0]])
                    assess_segment(setup,fut[use],roles,state,counts,rng)
            for name,m in state.items():
                for group in ("all","known_role"):
                    id_rows.append(dict(match_id=mid,league=league,method=name,candidates=group,**m[group]))
                for kind in ("teammate","same_role"):
                    qc_rows.append(dict(match_id=mid,league=league,method=name,corruption=kind,
                                        negative=m[kind][0],positive=m[kind][1]))
            audit.append(dict(match_id=mid,league=league,**counts))
        combine(historic,day)
    return pd.DataFrame(id_rows),pd.DataFrame(qc_rows),pd.DataFrame(audit)


def metrics(neg,pos):
    pn=pos.sum(1);nn=neg.sum(1)
    # Each bin ties. Give half credit to tied pairs and split budget at its boundary.
    wins=(pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)
    auc=np.divide(wins,pn*nn,out=np.full(len(pn),np.nan),where=pn*nn>0)
    n=(pos+neg)[:,::-1];positives=pos[:,::-1]
    budget=np.maximum(1,np.ceil(.01*(pn+nn)))
    before=n.cumsum(1)-n
    take=np.minimum(n,np.maximum(0,budget[:,None]-before))/n.clip(1)
    tp=(take*positives).sum(1)
    return np.stack([auc,tp/budget,(budget-tp)/nn.clip(1)],1)


def inference(ident,qc):
    output=[]
    individual={}
    leagues=sorted(ident.league.unique())
    for label in [*leagues,"pooled"]:
        subset=qc if label=="pooled" else qc[qc.league==label]
        matches=subset[["league","match_id"]].drop_duplicates().sort_values(["league","match_id"])
        # Same match multiplicities for all methods in each replicate, stratified by league.
        strata=[]
        for league,g in matches.groupby("league",sort=True):
            rng=np.random.default_rng([SEED+1, int.from_bytes(league.encode(),"little")])
            strata.append(rng.multinomial(len(g),np.full(len(g),1/len(g)),size=REPS))
        weights=np.concatenate(strata,axis=1).astype("float32")
        weights=np.vstack([np.ones((1,len(matches)),dtype="float32"),weights])
        scores={}
        for method in METHODS:
            for group in ("all","known_role"):
                g=ident[(ident.method==method)&(ident.candidates==group)]
                merged=matches.merge(g,on=["league","match_id"],how="left",validate="one_to_one")
                sums=weights@merged[["n","correct","nll"]].to_numpy("float32")
                scores[(method,group,"top1")]=sums[:,1]/sums[:,0]
                scores[(method,group,"nll")]=sums[:,2]/sums[:,0]
            for kind in ("teammate","same_role"):
                g=qc[(qc.method==method)&(qc.corruption==kind)]
                merged=matches.merge(g,on=["league","match_id"],how="left",validate="one_to_one")
                neg=weights@np.stack(merged.negative).astype("float32")
                pos=weights@np.stack(merged.positive).astype("float32")
                values=metrics(neg.astype(float),pos.astype(float))
                for j,metric in enumerate(("AUROC","precision_at_1pct","false_positive_rate_at_1pct")):
                    scores[(method,kind,metric)]=values[:,j]
        individual[label]=scores
    individual["equal_league"]={
        key:np.mean([individual[league][key] for league in leagues],axis=0)
        for key in individual[leagues[0]]}
    for label,scores in individual.items():
        for (method,view,metric),v in scores.items():
            base={"live9":"pregame9","live36":"pregame36","live_centroid":"pregame_centroid"}.get(method)
            row=dict(league=label,method=method,view=view,metric=metric,value=float(v[0]),
                     lower=float(np.nanquantile(v[1:],.025)),upper=float(np.nanquantile(v[1:],.975)))
            if base is not None:
                d=v-scores[base,view,metric]
                row.update(reference=base,difference=float(d[0]),difference_lower=float(np.nanquantile(d[1:],.025)),
                           difference_upper=float(np.nanquantile(d[1:],.975)))
            output.append(row)
    return pd.DataFrame(output)


def run(source,stage):
    if stage=="confirm" and not (ROOT/"FROZEN.json").is_file():
        raise ValueError("Confirmation requires the frozen protocol")
    folder=ROOT/"results"/stage/source
    frames=[]
    for league,path in source_dirs(source,stage):
        print("D11",source,league,stage,flush=True)
        frames.append(process_league(source,league,path,stage))
    ident,qc,audit=[pd.concat(rows,ignore_index=True) for rows in zip(*frames)]
    ident.to_parquet(folder/"actor_identification_matches.parquet",index=False)
    qc.to_parquet(folder/"attribution_risk_histograms.parquet",index=False)
    audit.to_csv(folder/"downstream_eligibility.csv",index=False)
    inference(ident,qc).to_csv(folder/"downstream_metrics.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["dev","confirm"])
    parser.add_argument("source",choices=["wys","sb"])
    a=parser.parse_args()
    run(a.source,a.stage)

"""Paired match-cluster estimates from held-out loss sums, including zero-exposure fixtures."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
NBOOT = 5000
SEED = 20261202


def drawings(n, seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),NBOOT)


def aligned(rows, ids, old, new, denom, measure, higher=False, law="model"):
    def select(name):
        s=rows.loc[rows[law]==name].set_index("match_id")[[denom,measure]]
        assert s.index.is_unique and set(s.index)<=set(ids)
        return s.reindex(ids,fill_value=0)
    a,b=select(old),select(new)
    assert np.array_equal(a[denom],b[denom])
    n=float(a[denom].sum())
    if n<=0: return None
    sign=-1 if higher else 1
    return np.c_[sign*(a[measure]-b[measure]),a[denom]],float(a[measure].sum()/n),float(b[measure].sum()/n)


def country(provider,code,mark):
    folder=D/"scores"/f"{provider}_{code}_{mark}"
    R=pd.read_csv(folder/"regular/regular_match.csv")
    S=pd.read_csv(folder/"subshift/per_match.csv")
    U=pd.read_csv(folder/"uncertainty/per_match.csv")
    files=pd.read_parquet(D/"data"/f"{provider}_{code}"/"fixtures.parquet")
    start="2017-12-01" if provider=="wy" else "2016-02-01"
    ids=files.loc[files.date>=start].sort_values(["date","match_id"]).match_id.to_numpy()
    assert set(R.match_id)==set(ids)
    primary="coarse" if provider=="wy" else "strict"
    stats={}
    for v in R.view.unique():
        for band in ("early","late"):
            r=R[(R.view==v)&(R.band==band)]
            for old in ("pregame_matched","fixed_matched","mlp_matched","fixed","mlp","prematch_full"):
                for denom,m,larger in [("events","nll_sum",False),("attacking_events","attacking_hits",True),
                                       ("windows","attacking_hits",True)]:
                    stats[f"regular/{v}/{band}/{old}/{denom}"]=aligned(r,ids,old,"gate",denom,m,larger)
            if v!="coarse" and "common_fine_events" in r:
                stats[f"regular/{v}/{band}/pregame_matched/common_fine"]=aligned(r,ids,"pregame_matched","gate","common_fine_events","common_fine_nll_sum")
    for (task,view,scope,k,h),rows in S.groupby(["task","view","scope","k","horizon"]):
        pairs=[("A","B"),("B","C"),("C","D"),("peer_C","C")] if task=="sub" else [("keep","half"),("keep","reset")]
        for old,new in pairs:
            if all(v in set(rows.model) for v in (old,new)):
                for measure,better in [("nll_sum",False),("top3_sum",True)]:
                    stats[f"{task}/{view}/{scope}/{k}/{h}/{new}-{old}/{measure}"]=aligned(rows,ids,old,new,"actions",measure,better)
    for band,rows in U.groupby("band"):
        for metric,better in [("joint_nll",False),("cover",True),("width",False),("interval_score",False)]:
            stats[f"uncertainty/{band}/{metric}"]=aligned(rows,ids,"mult","dm","windows",metric,better,law="law")
    return ids,{k:v for k,v in stats.items() if v is not None}


def run(provider,code_list,mark,output):
    panels=[country(provider,c,mark) for c in code_list]
    draws=[drawings(len(ids),SEED+i) for i,(ids,_) in enumerate(panels)]
    shared=sorted(set.intersection(*(set(p[1]) for p in panels)))
    # One concatenated matrix product per league for the repeated key denominators.
    out=[]
    gains=[]
    for i,((ids,stats),weights) in enumerate(zip(panels,draws)):
        nums,ds=np.stack([stats[k][0] for k in shared]).transpose(2,1,0)
        numer=weights@np.ascontiguousarray(nums)
        denom=weights@np.ascontiguousarray(ds)
        values=np.divide(numer,denom,out=np.full(numer.shape,np.nan),where=denom>0)
        gains.append(values)
        for j,k in enumerate(shared):
            mat,old,new=stats[k]
            point=mat[:,0].sum()/mat[:,1].sum()
            valid=values[:,j]
            valid=valid[np.isfinite(valid)]
            lo,hi=np.quantile(valid,[.025,.975])
            out.append(dict(league=code_list[i],contrast=k,matches=len(ids),effective_matches=int((mat[:,1]>0).sum()),n=int(mat[:,1].sum()),
                            old=old,new=new,gain=point,lo=lo,hi=hi,p_centered=(1+(abs(valid-point)>=abs(point)).sum())/(1+len(valid))))
    df=pd.DataFrame(out)
    average=np.mean(gains,axis=0)
    both=[]
    for j,k in enumerate(shared):
        block=df[df.contrast==k]
        point=block.gain.mean()
        dist=average[:,j]
        dist=dist[np.isfinite(dist)]
        lo,hi=np.quantile(dist,[.025,.975])
        both.append(dict(league="equal",contrast=k,matches=block.matches.sum(),effective_matches=block.effective_matches.sum(),n=block.n.sum(),
                         old=block.old.mean(),new=block.new.mean(),gain=point,lo=lo,hi=hi,p_centered=(1+(abs(dist-point)>=abs(point)).sum())/(len(dist)+1)))
    df=pd.concat([df,pd.DataFrame(both)],ignore_index=True)
    output.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(output,index=False)
    if code_list==["ita","esp"] and mark=="pass":
        keys=["regular/coarse/early/pregame_matched/events","sub/coarse/all/0/15/C-B/nll_sum"]
        primary=df[(df.league=="equal") & df.contrast.isin(keys)].copy().sort_values("p_centered")
        assert len(primary)==2
        primary["p_holm"]=np.minimum(1,np.maximum.accumulate(primary.p_centered.to_numpy()*[2,1]))
        primary["reject_05"]=primary.p_holm.le(.05)
        primary.to_csv(output.with_name("primary.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--provider",choices=["wy","sb"],required=True)
    p.add_argument("--leagues",nargs="+",required=True)
    p.add_argument("--mark",choices=["pass","all"],required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.provider,a.leagues,a.mark,a.out)

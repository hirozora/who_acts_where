"""Predeclared match-cluster inference for the on-ball window study.

Each positive gain favors the 'model' over its 'reference'. League aggregation is
event-weighted within a league and gives each eligible league equal weight.
"""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

B = 5000
SEED = 20261202
KEY = ["league", "match_id", "team_id", "cut"]
ID = ["experiment","stratum","model","reference","metric"]
MEASURES = ["model_sum","reference_sum","gain_sum","events"]
PRIMARY = ["M0","M1","M2","M3","M4","M5","M6","M7","M8"]
TOLERANCE = .005


def core_contrasts(frame, source):
    if frame.duplicated(KEY+["model"]).any():
        raise ValueError("Duplicate model/window rows")
    needed = PRIMARY + ["M1_liveMargins","M5_staticMargins"]
    if source == "sb":
        needed += ["M1_fine","M5_fine"]
    absent = set(needed)-set(frame.model)
    if absent:
        raise ValueError(f"Missing forecast models {absent}")
    if not np.allclose(frame.joint,frame.actor+frame.zone,rtol=1e-8,atol=1e-8):
        raise ValueError("Joint NLL does not decompose into actor and conditional zone NLL")
    metric_specs = [(name,"events",False) for name in ("joint","actor","zone")]
    metric_specs += [("full_hits","events",True),("attack_hits","attack_events",True),
                     ("window_joint","nonempty_windows",False)]
    frame=frame.copy()
    frame["nonempty_windows"]=(frame.events>0).astype(int)
    frame["window_joint"]=np.divide(frame.joint,frame.events,out=np.zeros(len(frame)),where=frame.events>0)
    rows=[]
    pairs=[("D1",m,"M1") for m in PRIMARY] + [("D1","M5",m) for m in ("M4","M6","M7","M8")]
    pairs += [("D2","M5","M1_liveMargins"),("D2","M5_staticMargins","M1")]
    if source=="sb":
        pairs += [("D5","M5_fine","M1_fine"),("D5","M5","M1_fine"),("D5","M5","M5_fine")]
    metrics=[s[0] for s in metric_specs]+["events","attack_events","nonempty_windows"]
    for band,cuts in dict(all=[15,30,60,75],early=[15,30],late=[60,75],
                          cut15=[15],cut30=[30],cut60=[60],cut75=[75]).items():
        part=frame[frame.cut.isin(cuts)]
        by=part.groupby(["model","league","match_id"],sort=True)[metrics].sum()
        for experiment,new,old in pairs:
            a=by.loc[new]; b=by.loc[old]
            if not a.index.equals(b.index):
                raise ValueError(f"{new}, {old} scored different matches in {band}")
            for column,den,higher in metric_specs:
                if not np.allclose(a[den],b[den]):
                    raise ValueError(f"Denominators differ for {new}, {old} {column}")
                v=pd.DataFrame({"model_sum":a[column],"reference_sum":b[column],
                    "gain_sum":(a[column]-b[column])*(1 if higher else -1),"events":a[den]}).reset_index()
                rows.append(v.assign(experiment=experiment,stratum=band,model=new,reference=old,metric=column))
    return pd.concat(rows,ignore_index=True)


def provider_calendar(frame, source):
    records=frame[["league","match_id","date"]].drop_duplicates().sort_values(["league","date","match_id"])
    if records.duplicated(["league","match_id"]).any():
        raise ValueError("More than one date per match")
    records=records.copy()
    records["date"]=pd.to_datetime(records.date).dt.strftime("%Y-%m-%d")
    return records


def exposure(calendar,source):
    date=calendar.date
    leagues=calendar.league.str.lower()
    if source=="wys":
        scored=leagues.isin(["ita","italy","esp","spain"]) & date.between("2017-12-01","2018-02-28")
        calibration=pd.Series(False,index=date.index)
        forward=date>"2018-02-10"
    elif source=="sb":
        scored=leagues.isin(["eng","england","fra","france"]) & (date>="2016-02-01")
        calibration=leagues.isin(["eng","england"]) & date.between("2016-01-01","2016-01-31")
        forward=date>="2016-01-01"
    else:
        raise ValueError(source)
    return {"all":calendar.index==calendar.index,"previously_scored":scored,
            "previously_calibrated":calibration, "outside_prior_scoring_and_calibration":~(scored|calibration),
            "after_development_cutoff":forward}


def holm(p):
    p=np.asarray(p,dtype=float)
    order=np.argsort(p,kind="stable")
    corrected=np.empty_like(p)
    corrected[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(order)-np.arange(len(order)))))
    return corrected


def centered_p(draws,point,margin,side):
    finite=draws[np.isfinite(draws)]
    if not len(finite):
        return 1.
    null=finite-point
    exc=(null>=point-margin) if side=="greater" else (null<=point-margin)
    return (1+exc.sum())/(len(finite)+1)


def draws_for(league,scope,n):
    salt=zlib.crc32(f"{scope}.{league}".encode())
    generator=np.random.default_rng(np.random.SeedSequence([SEED,salt]))
    return generator.multinomial(n,np.full(n,1/n),size=B).astype(float)


def stats_row(pt,raw,base,new,n,active,fixtures,groups):
    finite=raw[np.isfinite(raw)]
    bounds=np.quantile(finite,[.025,.05,.95,.975]) if len(finite) else np.full(4,np.nan)
    return dict(gain=pt,lo95=bounds[0],lo90=bounds[1],hi90=bounds[2],hi95=bounds[3],
                reference_value=base,model_value=new,denominator=n,exposed_matches=active,
                scored_fixtures=fixtures,league_count=groups,valid_draws=len(finite))


def test_family(stats,distribution,source,thresholds):
    rows=[]
    def add(h,k,criterion,margin,side,pairs=None):
        if k not in stats:
            rows.append(dict(hypothesis=h,criterion=criterion,gain=np.nan,lo95=np.nan,hi95=np.nan,
                             lo90=np.nan,hi90=np.nan,margin=margin,raw_p=1.,passes_effect_rule=False,
                             reason="No nonzero outcome denominator"))
            return
        s=stats[k]
        if side=="equivalent":
            checks=[stats[t]["lo90"]>-margin and stats[t]["hi90"]<margin for t in pairs]
            values=[max(centered_p(distribution[t],stats[t]["gain"],-margin,"greater"),
                        centered_p(distribution[t],stats[t]["gain"],margin,"less")) for t in pairs]
            p=max(values); rule=all(checks)
            reason="; ".join(f'{t[3]} [{stats[t]["lo90"]:.6f},{stats[t]["hi90"]:.6f}] p={v:.6f}'
                              for t,v in zip(pairs,values))
        elif side=="less":
            p=centered_p(distribution[k],s["gain"],margin,"less")
            rule=s["hi90"]<margin
            reason="One-sided upper margin"
        else:
            p=centered_p(distribution[k],s["gain"],0.,"greater")
            rule=s["lo95"]>0 and s["gain"]>=margin
            if h=="H2":
                rule=rule and s["min_league_gain"]>0
            reason="Minimum effect and positive 95% lower bound"
        rows.append(dict(hypothesis=h,criterion=criterion,**{z:s[z] for z in ["gain","lo95","hi95","lo90","hi90"]},
                         margin=margin,raw_p=p,passes_effect_rule=rule,reason=reason))
    add("H1a",("D1","all","M5","M1","zone"),"M5 vs M1 conditional zone NLL",thresholds["H1a"],"greater")
    add("H1b",("D1","all","M5","M1","actor"),"actor-share gain upper bound",thresholds["H1b"],"less")
    add("H2",("D2","all","M5","M1_liveMargins","joint"),"IPF live anchor; all leagues positive",0.,"greater")
    if source=="sb":
        add("H3",("D5","all","M5_fine","M1_fine","zone"),"conditional zone gain beyond recorded starting role",thresholds["H3"],"greater")
    tests=[("D1","all","M5",m,"joint") for m in ("M6","M7")]
    add("H4",tests[1],"M5 vs M6 and M7 joint NLL",TOLERANCE,"equivalent",tests)
    add("H5",("D6","primary_same_k0","selected","self","zone"),"selected predecessor model vs own prior, same role",0.,"greater")
    df=pd.DataFrame(rows)
    df["holm_p"]=holm(df.raw_p)
    df["passes"]=(df.holm_p<=.05)&df.passes_effect_rule
    return df


def per_provider(frame,tall,source,thresholds,stage):
    """Vectorize all contrasts against the same draws. Blank cells denote non-estimable strata."""
    calendar=provider_calendar(frame,source)
    data=tall.groupby(["league","match_id",*ID],observed=True,sort=True)[MEASURES].sum()
    if not data.index.droplevel(ID).unique().isin(pd.MultiIndex.from_frame(calendar[["league","match_id"]])).all():
        raise ValueError("An effect has match IDs outside the issued window cohort")
    keys=data.index.droplevel(["match_id","league"]).unique().tolist()
    key_index=pd.MultiIndex.from_tuples(keys,names=ID)
    rows=[]; hypothesis=None
    scopes=exposure(calendar,source) if stage=="confirm" else {"all":np.ones(len(calendar),bool)}
    for scope,mask in scopes.items():
        subset=calendar.loc[mask]
        if subset.empty: continue
        blocks=[]
        for league,ids in subset.groupby("league",sort=True):
            games=ids.match_id
            group=data.loc[league,:].reset_index() if league in data.index.get_level_values("league") else None
            if group is None: continue
            values={}
            for c in MEASURES:
                matrix=group.pivot(index="match_id",columns=ID,values=c).reindex(index=games,columns=key_index).fillna(0).to_numpy(float)
                values[c]=matrix
            w=draws_for(league,scope,len(games))
            den=values["events"]
            # Two matrix products; all contrasts reuse the same whole-match draws.
            bd=w@den
            num=w@values["gain_sum"]
            boot=np.divide(num,bd,out=np.full_like(num,np.nan),where=bd>0)
            total=den.sum(0)
            def ratio(c):
                return np.divide(values[c].sum(0),total,out=np.full(len(total),np.nan),where=total>0)
            pt=ratio("gain_sum"); old=ratio("reference_sum"); new=ratio("model_sum"); active=(den>0).sum(0)
            blocks.append((league,boot,pt,old,new,total,active,len(games)))
            for j,k in enumerate(keys):
                if total[j]:
                    rows.append(dict(scope=scope,league=league,**dict(zip(ID,k)),**stats_row(pt[j],boot[:,j],old[j],new[j],total[j],active[j],len(games),1)))
        primary_stats={}; primary_draws={}
        if not blocks: continue
        for j,k in enumerate(keys):
            relevant=[v for v in blocks if v[5][j]>0]
            if not relevant: continue
            subsets=[("equal",relevant)]
            if scope=="all" and len(relevant)>1:
                subsets += [(f"exclude_{block[0]}",[x for x in relevant if x[0]!=block[0]]) for block in relevant]
            for label,selected in subsets:
                pts=np.array([v[2][j] for v in selected])
                pt=pts.mean()
                boot=np.mean([v[1][:,j] for v in selected],axis=0)
                out=stats_row(pt,boot,np.mean([v[3][j] for v in selected]),np.mean([v[4][j] for v in selected]),
                    sum(v[5][j] for v in selected),sum(v[6][j] for v in selected),sum(v[7] for v in selected),len(selected))
                out["min_league_gain"]=pts.min()
                out["max_league_gain"]=pts.max()
                out["sd_league_gain"]=pts.std(ddof=1) if len(selected)>1 else np.nan
                rows.append(dict(scope=scope,league=label,**dict(zip(ID,k)),**out))
                if label=="equal" and scope=="all":
                    primary_stats[k]=out
                    if k[0] in ("D1","D2","D5","D6") and k[1] in ("all","primary_same_k0"):
                        primary_draws[k]=boot
        if scope=="all": hypothesis=test_family(primary_stats,primary_draws,source,thresholds)
    return pd.DataFrame(rows),hypothesis,calendar


def thresholds_from_core(frames):
    base={}
    for source,f in frames.items():
        part=f[f.model=="M1"].groupby("league")[["zone","actor","events"]].sum()
        base[source]=(part[["zone","actor"]].div(part.events,axis=0)).mean().to_dict()
    ratios={k:base["sb"][k]/base["wys"][k] for k in ["zone","actor"]}
    return {"wys":{"H1a":.02,"H1b":.01},"sb":{"H1a":.02*ratios["zone"],"H1b":.01*ratios["actor"],"H3":.02*ratios["zone"]},
            "development_equal_league_M1":base,"ratio_SB_to_WYS":ratios,"H4_margin":TOLERANCE}


def data_files(root,stage,source):
    folder=root/"results"/stage/source
    core=pd.read_parquet(folder/"core_windows.parquet")
    sequence=pd.read_parquet(folder/"sequence_windows.parquet")
    window_cols=[*KEY,"date","model","events","joint","actor","zone","full_hits","attack_hits","attack_events"]
    f=pd.concat([core[window_cols],sequence[window_cols]],ignore_index=True)
    for m in PRIMARY:
        if not set(map(tuple,f[f.model==m][KEY].to_numpy()))==set(map(tuple,f[f.model=="M5"][KEY].to_numpy())):
            raise ValueError(f"Unpaired {source} model {m}")
    vals=core_contrasts(f,source)
    trans=pd.read_csv(folder/"transitions_matches.csv")
    trans=trans.rename(columns={"base_nll_sum":"reference_sum","model_nll_sum":"model_sum"})
    out_columns=["league","match_id",*ID,*MEASURES]
    components=[vals,trans[out_columns],pd.read_csv(folder/"calibration_matches.csv")[out_columns]]
    for league in sorted(f.league.unique()):
        diagnostic=pd.read_csv(folder/league/"diagnostics_matches.csv")
        if set(diagnostic.league)!={league}: raise ValueError(f"Incorrect diagnostics league {league}")
        components.append(diagnostic[out_columns])
    return f, pd.concat(components,ignore_index=True)


def main(opts):
    base=opts.root.resolve()
    frames={}; samples={}
    for s in ("wys","sb"): frames[s],samples[s]=data_files(base,opts.stage,s)
    target=base/"results"/opts.stage/"statistics"
    target.mkdir(exist_ok=True,parents=True)
    if opts.stage=="dev":
        limits=thresholds_from_core(frames)
        (target/"thresholds.json").write_text(json.dumps(limits,indent=2)+"\n")
    else:
        if opts.thresholds is None: raise ValueError("Pass frozen --thresholds JSON for confirmation")
        limits=json.loads(opts.thresholds.read_text())
    for s in frames:
        table,tests,calendar=per_provider(frames[s],samples[s],s,limits[s],opts.stage)
        table.to_csv(target/f"{s}_contrasts.csv",index=False)
        tests.to_csv(target/f"{s}_hypotheses.csv",index=False)
        calendar.to_csv(target/f"{s}_cohort.csv",index=False)
    print(f"{opts.stage}: {target}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",choices=["dev","confirm"],required=True)
    p.add_argument("--thresholds",type=Path)
    main(p.parse_args())

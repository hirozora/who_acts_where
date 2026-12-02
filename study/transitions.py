"""Run substitution transfer and team transitions. See TRANSITIONS.md for estimands."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import draws_for
from transition_context import DISCOUNTS, Tally, d7, d8, d9
from transition_data import DEV_LEAGUES, HERE, LEAGUES, league_games, norm
from transition_models import KS, fit, loss, pack, probabilities, sub_records

IDCOLS = ["split","league","match_id","experiment","stratum","model","reference","metric"]
SUMCOLS = ["model_nll_sum","base_nll_sum","events","queries"]


def dev_bootstrap(df, inputs, target, denominators, calendars, scope):
    rates=[]
    samples=[]
    for league,matches in calendars.items():
        keep=(df["league"]==league)&inputs
        values=pd.DataFrame({"match_id":df["match_id"][keep],"gain":target[keep],"n":denominators[keep]})
        by_match=values.groupby("match_id")[["gain","n"]].sum().reindex(matches,fill_value=0.)
        n=by_match.n.to_numpy()
        if n.sum()==0: continue
        weights=draws_for(league,scope,len(n))
        num=weights@by_match.gain.to_numpy()
        den=weights@n
        samples.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>0))
        rates.append(float(by_match.gain.sum()/n.sum()))
    if not rates:
        raise ValueError("No eligible event for development substitution gating")
    draws=np.mean(samples,axis=0)
    return dict(gain=float(np.mean(rates)),ci95=np.nanquantile(draws,[.025,.975]).tolist(),
                leagues=len(rates),valid_draws=int(np.isfinite(draws).sum()))


def d6_scores(rows, pars, calendars):
    d = pack(rows)
    mask = (d["band"]=="primary") & (d["group"]=="same")
    prob = probabilities(d, pars)
    if "selected" not in pars:
        scores={}
        for m in ("R1","R2"):
            values=loss(prob[m+"_live"],d["y"][:,0])
            rates=[]
            for league in np.unique(d["league"]):
                cohort=mask & (d["league"]==league)
                total=d["y"][cohort,0].sum()
                if total:
                    rates.append(values[cohort].sum()/total)
            if not rates:
                raise ValueError("No development sample for H5 model selection")
            scores[m]=np.mean(rates)
        pars["selection_dev_equal_league_nll"]={m:float(v) for m,v in scores.items()}
        yy=d["y"][:,0]
        n=yy.sum(1)
        L={m:loss(prob[m],yy) for m in ["R1_live","R2_live","self"]}
        comparison=dev_bootstrap(d,mask,L["R1_live"]-L["R2_live"],n,calendars,"D6_gate")
        pars["R2_over_R1_selection_test"]=comparison
        pars["selected"]="R2" if comparison["ci95"][0]>0 else "R1"
        pars["development_gate"]={}
        for b,cohort in [("primary_all",d["band"]=="primary"),("primary_same",mask)]:
            pars["development_gate"][b]={m:dev_bootstrap(d,cohort,L["self"]-L[m],n,calendars,"D6_gate")
                                         for m in ["R1_live","R2_live"]}
    name=pars["selected"]
    prob["selected"]=prob[name+"_live"]
    prob["selected_static"]=prob[name+"_static"]
    blocks=[]
    base_frame=pd.DataFrame({k:d[k] for k in ("league","match_id","split")})

    def add(mask, exp, label, new, ref, metric, model_loss, ref_loss, n):
        part=base_frame.loc[mask].copy()
        if part.empty:
            return
        part=part.assign(model_nll_sum=model_loss[mask],base_nll_sum=ref_loss[mask],events=n[mask],queries=1)
        sums=part.groupby(["split","league","match_id"])[SUMCOLS].sum().reset_index()
        blocks.append(sums.assign(experiment=exp,stratum=label,model=new,reference=ref,metric=metric))

    for j,k in enumerate(KS):
        yy=d["y"][:,j]
        eligible=np.ones(len(yy),bool) if not k else d["seen"][:,j].sum(1)==k
        n=yy.sum(-1)
        probs={m:norm(pars["own_strength"]*p+d["seen"][:,j]) if k else p for m,p in prob.items()}
        scores={m:loss(p,yy) for m,p in probs.items()}
        for b in ("primary","firsthalf","other_secondhalf","all"):
            for group in ("all","same","different","unknown"):
                band=eligible.copy()
                if b!="all": band &= d["band"]==b
                if group!="all": band &= d["group"]==group
                key=f"{b}_{group}_k{k}"
                if b=="primary" and not k:
                    pairs=[(m,"self") for m in ("selected","R1_live","R2_live","R3","copy","copy_static","selected_static")]
                    pairs+=[("selected","selected_static"),("R3","selected")]
                else:
                    pairs=[("selected","self")]
                for m,ref in pairs:
                    add(band,"D6",key,m,ref,"zone",scores[m],scores[ref],n)
    yy=d["common"]
    n=yy.sum(-1)
    after_first=norm(pars["own_strength"]*prob["selected"]+d["first_seen"])
    for group in ("all","same","different","unknown"):
        mask=d["band"]=="primary"
        if group!="all": mask &= d["group"]==group
        add(mask,"D12",f"sub_clock_common_{group}","first_action","minute","zone",
            loss(after_first,yy),loss(prob["selected"],yy),n)
    cases=base_frame.assign(team_id=d["team"],entrant=d["player"],minute=d["minute"],
            band=d["band"],role_group=d["group"],events=d["y"][:,0].sum(-1).astype(int),
            self_nll=loss(prob["self"],d["y"][:,0]),selected_nll=loss(prob["selected"],d["y"][:,0]),
            static_nll=loss(prob["selected_static"],d["y"][:,0]),
            donor_observations=d["hist"][:,0].sum(-1).astype(int),
            first_target_events=n.astype(int),first_known=d["first_seen"].sum(-1).astype(int))
    return pd.concat(blocks,ignore_index=True),cases


def save_side_tables(a, split, target, f):
    def emit(rows, columns, file):
        df=pd.DataFrame(rows,columns=columns.split())
        res=df[df.split==split].copy()
        res.to_csv(target/file,index=False)
        return res
    emit(a.red_counts,"split league match_id team_id dismissed period sec "+" ".join(
        [f"{pre}_z{z}" for pre in ["before","after"] for z in range(9)]),"red_zone_counts.csv")
    changes=emit(a.cases,"split league match_id team_id player_id old_position new_position match_second events "+
         " ".join([f"nll_discount_{v:g}" for v in DISCOUNTS]),"tactical_shift_cases.csv")
    speed=emit(a.speed,"split league match_id team_id player_id match_second old_position new_position old_lane new_lane discount observed_events first_recognition_k",
               "lateral_recognition_cases.csv")
    matched=emit(a.eligible,"split league match_id team_id match_second group matched","teammate_matching.csv")
    # The probability of detection is an empirical cumulative incidence of confirmed
    # recognition, plus a conditional fraction among episodes observable to each k.
    sums=[]
    if f is not None and not speed.empty:
        for (league,discount),group in speed.groupby(["league","discount"]):
            if discount not in {1.,f}: continue
            for k in range(11):
                success=group.first_recognition_k.le(k)
                observed=(group.observed_events>=k)|success
                sums.append([league,discount,k,len(group),int(observed.sum()),int(success.sum())])
    pd.DataFrame(sums,columns=["league","discount","k","episodes","observed_or_detected","detected"]).to_csv(
        target/"lateral_recognition_curve.csv",index=False)
    return dict(shift_player_episodes=len(changes),distinct_matched_teammate_windows=int(matched.matched.sum()),
                distinct_eligible_teammate_windows=len(matched))


def calculate(provider,phase):
    pname="wys" if provider=="wy" else provider
    cfg=HERE/"models"/f"{pname}_transitions.json"
    split="dev" if phase=="develop" else "confirm"
    target=HERE/"results"/split/pname
    target.mkdir(parents=True,exist_ok=True)
    rows=[]
    a=Tally()
    calendars={}
    unknown_edges=[]
    for league in (DEV_LEAGUES if phase=="develop" else LEAGUES)[provider]:
        print(f"{phase} {provider} {league}",flush=True)
        calendars[league]=[]
        for g,profile in league_games(provider,league,phase):
            if g.fx.split==split:
                calendars[league].append(g.fx.match_id)
                unavailable=g.subs[(g.subs.entrant<=0)|(g.subs.outgoing<=0)]
                unknown_edges.extend([league,g.fx.match_id,s.team_id,s.period,s.sec,s.entrant,s.outgoing]
                                     for s in unavailable.itertuples())
            rows.extend(sub_records(g,profile,league))
            d7(g,profile,league,a)
            if provider=="sb": d8(g,profile,league,a)
            d9(g,profile,league,a)

    marks=pd.DataFrame([(*k,*v) for k,v in a.values.items()],columns=IDCOLS+SUMCOLS)
    if phase=="develop":
        pars=fit(rows)
        if provider=="sb":
            grid=marks[(marks.split=="cal")&(marks.experiment=="D8")].groupby("model").model_nll_sum.sum()
            # Prefer retaining old evidence when two candidate discounts tie exactly.
            pars["discount"]=min(reversed(DISCOUNTS),key=lambda f:grid.loc[f"discount_{f:g}"])
        else:
            pars["discount"]=None
    else:
        pars=json.loads(cfg.read_text())
    if provider=="sb":
        choose=f"discount_{pars['discount']:g}"
        chosen=marks[(marks.experiment=="D8")&(marks.model==choose)].assign(model="discount")
        marks=pd.concat([marks,chosen],ignore_index=True)
    main,cases=d6_scores([r for r in rows if r["split"]==split],pars,calendars)
    if phase=="develop":
        cfg.write_text(json.dumps(pars,indent=2)+"\n")
    cases.to_csv(target/"substitution_cases.csv",index=False)
    df=pd.concat([marks[marks.split==split],main],ignore_index=True)
    df["provider"]=pname
    df["gain_sum"]=df.base_nll_sum-df.model_nll_sum
    did=df.metric=="paired_gain_difference"
    df.loc[did,"gain_sum"]=-df.loc[did,"gain_sum"]
    if df.duplicated(IDCOLS).any() or not np.isfinite(df[SUMCOLS+["gain_sum"]]).all().all():
        raise ValueError("Invalid transition match statistics")
    df["events"]=df.events.astype(int)
    df["queries"]=df.queries.astype(int)
    diagnostic=save_side_tables(a,split,target,pars["discount"])
    diag=df.groupby(["league","experiment","stratum","model","reference","metric"])[
        ["events","queries","gain_sum","model_nll_sum","base_nll_sum"]].sum().reset_index()
    denom=diag.events.replace(0,np.nan)
    diag["gain"]=diag.gain_sum/denom
    diag["reference_value"]=diag.base_nll_sum/denom
    diag["model_value"]=diag.model_nll_sum/denom
    diag.to_csv(target/"transitions_league_means.csv",index=False)
    primary=df[(df.experiment=="D6")&(df.stratum=="primary_same_k0")&(df.model=="selected")&(df.reference=="self")]
    pd.DataFrame(unknown_edges,columns=["league","match_id","team_id","period","sec","entrant","outgoing"]).to_csv(
        target/"substitution_unknown_ids.csv",index=False)
    diagnostic.update(substitutions_all=len(cases),substitutions_unnamed=len(unknown_edges),scored_same_role_actions=int(primary.events.sum()),
                      same_role_primary_subs=int(primary.queries.sum()),
                      selected_model=pars["selected"],shift_discount=pars["discount"])
    (target/"transition_support.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
    tmp=target/"transitions_matches.tmp"
    df.to_csv(tmp,index=False)
    tmp.replace(target/"transitions_matches.csv")
    print(json.dumps(diagnostic),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="phase",required=True)
    dev=cmd.add_parser("develop")
    dev.add_argument("--provider",choices=["wy","sb"])
    confirm=cmd.add_parser("confirm")
    confirm.add_argument("--layer",choices=["A","B"],required=True)
    args=parser.parse_args()
    if args.phase=="confirm":
        if not (HERE/"FROZEN.json").is_file():
            parser.error("Confirmation requires the central FROZEN.json.")
        provider="wy" if args.layer=="A" else "sb"
        path=HERE/"results"/"confirm"/("wys" if provider=="wy" else "sb")/"transitions_matches.csv"
        if path.exists(): parser.error(f"Confirmation already scored in {path}")
        calculate(provider,"confirm")
    else:
        if (HERE/"FROZEN.json").exists(): parser.error("Development was frozen.")
        for provider in ([args.provider] if args.provider else ["wy","sb"]):
            calculate(provider,"develop")

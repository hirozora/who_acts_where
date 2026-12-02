import numpy as np
import pandas as pd

from inference import B, PRIMARY, centered_p, core_contrasts, exposure, holm, per_provider, thresholds_from_core


def synthetic():
    rows,subs=[],[]
    for league,weights in [("ita",[10,20,40]),("esp",[10,10,10])]:
        for mid, n in enumerate(weights):
            improvement = (.04 if league=="esp" else .12)+(mid-1)*.005
            for model in PRIMARY+["M1_liveMargins","M5_staticMargins","M1_fine","M5_fine"]:
                g=improvement if model in ("M5","M6","M7","M5_staticMargins","M5_fine") else 0
                for cut in [15,30,60,75]:
                    rows.append(dict(league=league,match_id=mid,date=f"2018-01-0{mid+1}",team_id=1,
                           cut=cut,model=model,events=n,actor=2*n,zone=(1-g)*n,
                           joint=(3-g)*n,attack_events=n,attack_hits=n*.3,full_hits=n*.2))
            if mid==0:
                subs.append(dict(league=league,match_id=mid,experiment="D6",stratum="primary_same_k0",
                          model="selected",reference="self",metric="zone",events=1,
                          model_sum=.2,reference_sum=.3,gain_sum=.1))
    return pd.DataFrame(rows),pd.DataFrame(subs)


def test_counting_and_hypotheses():
    f,s=synthetic()
    vals=core_contrasts(f,"sb")
    vals=pd.concat([vals,s],ignore_index=True)
    limits=thresholds_from_core({"wys":f,"sb":f})["sb"]
    a,h,_=per_provider(f,vals,"sb",limits,"dev")
    k=(a.scope=="all")&(a.league=="equal")&(a.experiment=="D1")&(a.stratum=="all")&(a.model=="M5")&(a.reference=="M1")&(a.metric=="zone")
    v=a[k].iloc[0]
    n=10+20+40
    expected=(.04+(.115*10+.12*20+.125*40)/n)/2
    assert abs(v.gain-expected)<1e-12 and v.denominator==400
    assert set(h.hypothesis)=={"H1a","H1b","H2","H3","H4","H5"}
    assert h.passes.all()
    special=a[(a.experiment=="D6")&(a.league=="equal")].iloc[0]
    assert special.denominator==2 and special.exposed_matches==2 and special.scored_fixtures==6
    assert 0<special.valid_draws<B


def test_bootstrap_sides_and_holm():
    np.testing.assert_allclose(holm([.04,.005,.2]),[.08,.015,.2])
    draws=np.array([.009,.01,.011])
    assert centered_p(draws,.01,0.,"greater")==.25
    assert centered_p(draws,.01,.005,"less")==1.
    assert centered_p(draws,.01,.02,"less")==.25
    f,_=synthetic()
    c=f[["league","match_id","date"]].drop_duplicates()
    assert exposure(c,"wys")["previously_scored"].all()
    assert not exposure(c,"wys")["after_development_cutoff"].any()

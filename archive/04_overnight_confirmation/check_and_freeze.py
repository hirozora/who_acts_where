"""Check replications and calibration before permitting Italy/Spain extraction or scoring."""
from datetime import datetime, timezone
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
EVAL=[("wy","eng",69),("wy","fra",40),("wy","ger",36),("sb","eng",150),("sb","fra",149)]


def regular_check(prefix, view, expected):
    match=pd.read_csv(prefix/"regular/regular_match.csv")
    entries=pd.read_parquet(prefix/"regular/regular_windows.parquet")
    out={}
    by_query=entries.groupby(["match_id","team_id","cut"])
    np.testing.assert_allclose(by_query.prob.sum().values,1,rtol=0,atol=1e-10)
    assert entries.prob.gt(0).all() and len(by_query.size().index.unique())==len(by_query)
    assert not entries.duplicated(["match_id","team_id","cut","player_id","zone"]).any()
    for band,query in [("early",entries.cut<45),("late",entries.cut>=45)]:
        cell=entries[query].copy()
        cell["loss"]=-np.log(cell.prob)*cell["count"]
        truth=cell.groupby("match_id")[["loss","count"]].sum().sort_index()
        selected=match[(match.model=="gate") & (match.view==view) & (match.band==band)].set_index("match_id").sort_index()
        assert len(selected)==expected and truth.index.equals(selected.index)
        np.testing.assert_array_equal(truth["count"],selected.events)
        np.testing.assert_allclose(truth.loss,selected.nll_sum,rtol=1e-12)
        out[band]={"matches":expected,"events":int(selected.events.sum()),"windows":int(selected.windows.sum())}
    return out


def main():
    frozen=D/"models/CONFIRMATION_FREEZE.json"
    if frozen.exists(): raise SystemExit("Confirmation already frozen")
    for provider in ("sb","wy"):
        assert (D/f"logs/final_{provider}.exit").read_text().strip()=="0"
    for code,n in [("eng",150),("fra",149)]:
        audit=json.loads((D/f"logs/qa_regular_sb_{code}.json").read_text())
        assert audit["matches"]==n and audit["max_match_loss_difference"]<1e-7
    assert json.loads((D/"subshift_qa_results.json").read_text())["clock_edges"]=="passed"
    for name in ["bridge_pass","bridge_all","statsbomb_pass"]:
        assert (D/f"tables/{name}.csv").is_file()
    archive=pd.read_csv(D.parent/"substitution_transfer/run_01/per_match.csv")
    checks={}
    for provider,code,n in EVAL:
        data=D/"data"/f"{provider}_{code}"
        ms=pd.read_parquet(data/"fixtures.parquet")
        start="2017-12-01" if provider=="wy" else "2016-02-01"
        active=ms[ms.date>=start].match_id
        assert len(active)==n
        if provider=="sb":
            qa=json.loads((data/"source_audit.json").read_text())
            assert qa["entrant_coarse_role_audit_mismatches"]==0 and qa["subs_with_strict_fine_at_issue"]["entrant"]==0
        for mark in (["pass","all"] if provider=="wy" else ["pass"]):
            key=f"{provider}_{code}_{mark}"
            prefix=D/"scores"/key
            view="coarse" if provider=="wy" else "strict"
            checks[key]=regular_check(prefix,view,n)
            r=json.loads((prefix/"regular/regular_summary.json").read_text())
            assert r["max_ipf_error"]<1e-7 and r["out_of_fit"]
            u=pd.read_csv(prefix/"uncertainty/windows.csv")
            assert set(u.match_id)==set(active) and np.isfinite(u.joint_nll).all()
            pair=u.groupby(["match_id","cut","team_id"])
            assert (pair.size()==2).all() and (pair.total_mean.nunique()==1).all() and (pair.top5_expected.nunique()==1).all()
            subs=pd.read_csv(prefix/"subshift/per_match.csv")
            sub=subs[(subs.task=="sub") & (subs.view==view) & (subs.scope=="all") & (subs.k==0)]
            a=sub[sub.model=="B"].set_index("match_id").sort_index()
            b=sub[sub.model=="C"].set_index("match_id").sort_index()
            assert a.index.equals(b.index) and a.actions.equals(b.actions) and a.actions.sum()>0
            assert set(a.index)<=set(active)
            checks[key]["cold_actions"]=int(a.actions.sum())
            if mark=="all":
                league={"eng":"England","fra":"France","ger":"Germany"}[code]
                old=archive[(archive.league==league) & (archive.group=="all") & (archive.entrant_actions_seen==0) & archive.model.isin(list("ABCD"))]
                cur=sub[sub.model.isin(list("ABCD"))]
                m=old.merge(cur,on=["match_id","model"],validate="one_to_one")
                assert len(m)==len(old)==len(cur)
                np.testing.assert_array_equal(m.actions_x,m.actions_y)
                np.testing.assert_allclose(m.sum_nll,m.nll_sum,rtol=1e-11)
                checks[key]["legacy_matched_rows"]=len(m)
    for provider in ("wy","sb"):
        for mark in (["pass","all"] if provider=="wy" else ["pass"]):
            cutoff="2017-12-01" if provider=="wy" else "2016-02-01"
            r=json.loads((D/f"models/regular_{provider}_{mark}.json").read_text())
            c=json.loads((D/f"models/subshift_{provider}_{mark}.json").read_text())
            u=json.loads((D/f"models/uncertainty_{provider}_{mark}.json").read_text())
            assert r["calibration_stop"]==c["stop"]==cutoff and r["refit_stop"]<cutoff
            assert u["calibration_matches"]==r["calibration_matches"] and 0<=u["rho"]<=.6
    # Snapshot actual scripts, dependencies, and numeric parameters at the point of release.
    copies=[*D.glob("*.py"),D/"run_arm.sh",D/"PROTOCOL.md",*D.glob("models/*.json"),
            *D.parent.glob("*.py"),*(D.parent/"method_study").glob("*.py"),*(D.parent/"substitution_transfer").glob("*.py")]
    with tarfile.open(D/"models/frozen_source.tar.gz","x:gz") as tar:
        for path in copies:
            tar.add(path,arcname=str(path.relative_to(D.parent)))
    frozen.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),checks=checks,
          confirmation={"leagues":["ita","esp"],"start":"2017-12-01","stop_exclusive":"2018-03-01",
          "counts":[121,127],"primary_mark":"pass","bootstrap_reps":5000,"adjustment":"Holm"}),
          indent=2)+"\n")
    print(frozen,flush=True)


if __name__=="__main__":
    main()

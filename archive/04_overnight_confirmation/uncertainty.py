"""Fixed player-zone means, forecast NB volumes, and forecast allocation uncertainty."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

STUDY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STUDY / "method_study"), str(STUDY)]
from window_volume import fit_nb, interval_score
from window_count_uncertainty import improvement, score_args


def features(folder, mark, start, stop):
    """Historical volume by team/time of game, plus actually seen preceding 15 minutes."""
    f = pd.read_parquet(folder/"fixtures.parquet", filters=[("date","<=",stop)]).sort_values(["date","match_id"])
    filters = [("match_id","in",f.match_id.tolist())]
    if mark == "pass":
        filters += [("is_pass","==",True)]
    a = pd.read_parquet(folder/"actions.parquet",columns=["match_id","team_id","period","t"],filters=filters)
    games = dict(tuple(a.groupby("match_id",sort=False)))
    priors = defaultdict(lambda: np.zeros(2))
    out = {}
    for day,group in f.groupby("date"):
        updates = []
        for match in group.match_id:
            for team, row in games[match].groupby("team_id",sort=False):
                period = row.period.to_numpy()
                t = row.t.to_numpy()
                for cut in (15,30,60,75):
                    sec = 60*cut
                    same_half = period == (1 if cut<45 else 2)
                    recent = np.count_nonzero(same_half & (t>=sec-900) & (t<sec-2))
                    count = np.count_nonzero(same_half & (t>=sec) & (t<sec+900))
                    if day >= start:
                        global_count, global_games = priors[cut]
                        team_count, team_games = priors[team,cut]
                        assert global_games > 0
                        prior = (team_count+5*global_count/global_games)/(team_games+5)
                        out[match,team,cut] = ([1.,float(cut in (30,75)),np.log((recent+1)/60),
                                                np.log(prior/60)],count)
                    updates.append((team,cut,count))
        for team,cut,count in updates:
            priors[cut] += [count,1]
            priors[team,cut] += [count,1]
    return out


def beta_quadrature(q, kappa, order):
    """Gauss-Jacobi quadrature for the normalized Beta law via Golub-Welsch."""
    alpha, beta = kappa*(1-q)-1, kappa*q-1
    s = alpha+beta
    n = np.arange(1,order,dtype=float)
    diag = np.r_[(beta-alpha)/(s+2),(beta-alpha)*s/((2*n+s)*(2*n+s+2))]
    m = n[1:]
    off = np.r_[4*(1+alpha)*(1+beta)/((2+s)**2*(3+s)),
                4*m*(m+alpha)*(m+beta)*(m+s)/((2*m+s)**2*((2*m+s)**2-1))]
    points, vec = eigh_tridiagonal(diag,np.sqrt(off))
    return (points+1)/2, vec[0]**2


def limits(mu, size, q, rho, order=32):
    # NB thinned with a fixed Q is NB(mu*Q, size). DM gives Q a Beta law.
    prob0 = size/(size+mu*q)
    simple = nbinom.ppf([.1,.9],size,prob0).astype(int)
    if rho == 0:
        return simple,simple
    nodes, weights = beta_quadrature(q,(1-rho)/rho,order)
    np.testing.assert_allclose([weights.sum(),weights@nodes],[1,q],atol=1e-11)
    p_n = size/(size+mu*nodes)
    upper = int(nbinom.ppf(.900000001,size,size/(size+mu)))
    def quantile(level):
        lo, hi = -1, upper
        while hi-lo>1:
            mid = (lo+hi)//2
            if nbinom.cdf(mid,size,p_n)@weights >= level:
                hi=mid
            else:
                lo=mid
        return hi
    return simple,np.array([quantile(.1),quantile(.9)])


def panel(args):
    frame = pd.read_parquet(args.windows)
    x, obs, keys = [], [], []
    volume = features(args.data,args.mark,frame.date.min(),frame.date.max())
    for key, group in frame.groupby(["match_id","team_id","cut"],sort=False):
        # Last nine cells must be OTHER; named IDs and zones break probability ties.
        group = group.assign(other=group.player_id.eq(-1)).sort_values(["other","player_id","zone"])
        p,y = group.prob.to_numpy(),group["count"].to_numpy(int)
        assert abs(p.sum()-1)<1e-10 and (p>0).all() and (y>=0).all()
        assert group.player_id.iloc[:-9].ge(0).all() and group.player_id.iloc[-9:].eq(-1).all()
        feat, n = volume[key]
        assert n == y.sum()
        x.append(feat)
        obs.append(score_args(p,y))
        keys.append(key)
    return np.asarray(x),obs,keys


def main(args):
    x,obs,keys = panel(args)
    n = np.array([row[4] for row in obs])
    if args.mode == "fit":
        if args.data.name not in ("wy_eng","sb_eng"):
            raise ValueError("Expected English calibration league")
        coeff,size = fit_nb(x,n)
        objective = lambda rho: -improvement(obs,rho).mean()
        fit = minimize_scalar(objective,bounds=(0,.6),method="bounded",options={"xatol":1e-11})
        assert fit.success
        rho=min([0.,float(fit.x),.6],key=objective)
        out=dict(rho=rho,nb_size=size,nb_coeff=coeff.tolist(),mark=args.mark,windows=len(n),
                 calibration_matches=len({k[0] for k in keys}),calibration_table=str(args.windows))
        args.out.write_text(json.dumps(out,indent=2)+"\n")
        return
    model=json.loads(args.model.read_text())
    assert model["mark"]==args.mark
    rho,size=model["rho"],model["nb_size"]
    mu=np.exp(x@model["nb_coeff"])
    delta=improvement(obs,rho)
    nb_nll=-nbinom.logpmf(n,size,size/(size+mu))
    rows=[]
    for i, ((mid,team,cut), row) in enumerate(zip(keys,obs)):
        q,y=row[-2:]
        bands=limits(mu[i],size,q,rho)
        if i%64==0:
            np.testing.assert_array_equal(bands,limits(mu[i],size,q,rho,64))
        for mode,(lo,hi),gain in zip(("mult","dm"),bands,(0.,delta[i])):
            rows.append(dict(match_id=mid,team_id=team,cut=cut,law=mode,windows=1,actions=n[i],
                total_mean=mu[i],top5_expected=mu[i]*q,top5_actual=int(y),lo80=lo,hi80=hi,
                cover=int(lo<=y<=hi),width=int(hi-lo),interval_score=float(interval_score(lo,hi,y)),
                joint_nll=float(nb_nll[i]+row[2]-gain)))
    df=pd.DataFrame(rows)
    assert np.isfinite(df.joint_nll).all()
    args.out.mkdir(exist_ok=True,parents=True)
    df.to_csv(args.out/"windows.csv",index=False)
    df["band"]=np.where(df.cut<45,"early","late")
    df.groupby(["band","match_id","law"])[["windows","joint_nll","cover","width","interval_score"]].sum().to_csv(args.out/"per_match.csv")
    df.groupby(["band","law"])[["joint_nll","cover","width","interval_score","total_mean","top5_expected","top5_actual"]].mean().to_csv(args.out/"summary.csv")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["fit","score"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--mark",choices=["pass","all"],required=True)
    p.add_argument("--windows",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",type=Path)
    main(p.parse_args())

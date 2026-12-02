"""Issue a distribution for total team actions and their allocation before the next 15 minutes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import betabinom, nbinom

from window_count_uncertainty import improvement, score_args, window_vectors
from window_roles import active_at


def volume_features(data):
    table = pd.read_parquet(
        data / "actions.parquet", columns=["match_id", "kickoff", "period", "event_sec", "team_id"]
    )
    matches = table[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"])
    matches["order"] = np.arange(len(matches))
    matches["day"] = pd.to_datetime(matches.kickoff, unit="s", utc=True).dt.date
    halves = dict(tuple(table.loc[table.period == "1H"].groupby("match_id")))
    assert len(matches) == 266 and len(halves) == 266
    league, clubs = defaultdict(lambda: np.zeros(2)), defaultdict(lambda: np.zeros(2))
    features = {}
    for _, day in matches.groupby("day", sort=True):
        updates = []
        for game in day.itertuples():
            for team, row in halves[game.match_id].groupby("team_id"):
                for minute in (15, 30):
                    t, sec = row.event_sec, 60 * minute
                    recent = int(((t >= sec - 900) & (t < sec - 2)).sum())
                    future = int(((t >= sec) & (t < sec + 900)).sum())
                    if game.order >= 140:
                        pop = league[minute]
                        mine = clubs[team, minute]
                        assert pop[1] > 0
                        prior = (mine[0] + 5 * pop[0] / pop[1]) / (mine[1] + 5)
                        features[game.match_id, team, minute] = (
                            np.array(
                                [1.0, float(minute == 30), np.log((recent + 1) / 90), np.log(prior / 90)]
                            ),
                            future,
                        )
                    updates.append((team, minute, future))
        for team, minute, future in updates:
            league[minute] += [future, 1]
            clubs[team, minute] += [future, 1]
    return features


def fit_nb(x, y):
    def loss(par):
        b, size = par[:-1], np.exp(par[-1])
        mu = np.exp(x @ b)
        prob = size / (size + mu)
        logp = gammaln(y + size) - gammaln(y + 1) - gammaln(size) + size * np.log(prob) + y * np.log1p(-prob)
        db = x.T @ (size * (y - mu) / (size + mu))
        dr = size * np.sum(digamma(y + size) - digamma(size) + np.log(prob) + 1 - (y + size) / (size + mu))
        return -logp.mean(), -np.r_[db, dr] / len(y)

    start = np.r_[np.log(y.mean()), 0.0, 0.0, 0.0, np.log(25.0)]
    res = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * 4 + [(-6, 14)],
        options={"ftol": 1e-14, "gtol": 1e-8},
    )
    assert res.success, res.message
    return res.x[:-1], float(np.exp(res.x[-1]))


def quantiles(pmf):
    return np.searchsorted(np.cumsum(pmf), [0.1, 0.9]).astype(int)


def interval_score(lo, hi, y):
    return (hi - lo) + 10 * np.maximum(lo - y, 0) + 10 * np.maximum(y - hi, 0)


def shortlist_laws(mu, size, q, kappa, y):
    # NB under binomial thinning stays NB with the same size. For the DM,
    # marginalize over every possible N directly up to a controlled tail.
    ndist = nbinom(size, size / (size + mu))
    n = np.arange(int(ndist.ppf(1 - 1e-11)) + 1)
    nprob = ndist.pmf(n)
    assert 1 - nprob.sum() < 1.1e-11 and y <= n[-1]
    dist0 = nbinom(size, size / (size + mu * q))
    lo0, hi0 = dist0.ppf([0.1, 0.9]).astype(int)
    k = np.arange(len(n))[:, None]
    allocation = betabinom.pmf(k, n[None, :], kappa * q, kappa * (1 - q))
    probs = allocation @ nprob
    np.testing.assert_allclose(probs.sum(), nprob.sum(), atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(np.arange(len(n)) @ probs, mu * q, atol=2.0e-7, rtol=0.0)
    lo1, hi1 = quantiles(probs)
    return [(lo0, hi0, -dist0.logpmf(y)), (lo1, hi1, -np.log(probs[y]))]


def describe_intervals(intervals, y):
    lo, hi = intervals.T
    return {
        "coverage": float(np.mean((lo <= y) & (y <= hi))),
        "mean_width": float(np.mean(hi - lo)),
        "mean_interval_score_80": float(interval_score(lo, hi, y).mean()),
    }


def main(a):
    coeff = json.loads(a.gate.read_text())
    previous = json.loads(a.conditional.read_text())
    settings = json.loads(a.joint.read_text())["choices"]
    assert coeff["fit_matches"] == 52 and previous["calibration_matches"] == 59
    rho, kappa = previous["rho_intrawindow"], previous["concentration"]
    features = volume_features(a.data)
    x_train, y_train, xt, gt, obs = [], [], [], [], []
    example = None
    for order, key, p, y in window_vectors(a.data, coeff["calibration"]["trainable"], settings):
        if order < 140:
            continue
        x, n = features[key]
        assert y.sum() == n
        if order < 199:
            x_train.append(x)
            y_train.append(n)
        else:
            game, team, cutoff = key
            choice = (order, cutoff, team)
            if example is None or choice < example["choice"]:
                example = {
                    "choice": choice,
                    "row": len(xt),
                    "key": key,
                    "named_count": len(p) // 9 - 1,
                    "places": np.argsort(-p[:-9], kind="stable")[:5],
                }
            xt.append(x)
            gt.append(key[0])
            obs.append(score_args(p, y))
    assert len(x_train) == 236 and len(obs) == 268
    b, size = fit_nb(np.stack(x_train), np.array(y_train))
    mu = np.exp(np.stack(xt) @ b)
    q, y, n = np.array([[v[-2], v[-1], v[4]] for v in obs]).T
    n = n.astype(int)
    y = y.astype(int)
    ndist = nbinom(size, size / (size + mu))
    nll_n = -ndist.logpmf(n)
    assert np.isfinite(nll_n).all()
    total_intervals = np.stack([ndist.ppf(0.10), ndist.ppf(0.90)], axis=1)
    multi = nll_n + np.array([v[2] for v in obs])
    delta = improvement(obs, rho)
    vec = [multi, multi - delta]
    projection = np.array([shortlist_laws(m, size, prob, kappa, k) for m, prob, k in zip(mu, q, y)])
    assert np.isfinite(projection).all()
    matches, ix = np.unique(gt, return_inverse=True)
    assert len(matches) == 67
    groups = np.bincount(ix)
    assert (groups == 4).all()
    bs = np.random.default_rng(20261201).multinomial(
        len(matches), np.full(len(matches), 1 / len(matches)), 10000
    )

    def paired(d):
        draw = (bs @ np.bincount(ix, weights=d)) / (bs @ groups)
        return {
            "mean_improvement": float(d.mean()),
            "paired_match_95": np.quantile(draw, [0.025, 0.975]).tolist(),
        }

    names = ("NB_and_multinomial", "NB_and_Dirichlet_multinomial")
    out = {
        "design": "England_train only. First 88 warmup, 52 fit published lane gate, next 59 fit the three-predictor team-quantity NB regression and one previously fixed allocation dispersion, final reused 67 score. Both whole-window laws issue P(C|H) at 15 and 30 minutes. No observed target N is required as input. The shortlist always comprises five named player-region cells picked over all nine pitch zones at the forecast cutoff; future contributions by any outsider count in the total team-action model.",
        "inputs": {k: str(getattr(a, k)) for k in ("data", "gate", "conditional", "joint")},
        "held": {"matches": len(matches), "windows": len(n), "actions": int(n.sum())},
        "nb": {
            "coefficients_order": [
                "intercept",
                "minute30",
                "log((previous15min_team_count+1)/90)",
                "log(prior_team_mean_same_cutoff/90)",
            ],
            "coefficients": b.tolist(),
            "size": size,
            "prior_pseudo_team_windows": 5,
            "mean_observed": float(n.mean()),
            "mean_predicted": float(mu.mean()),
            "mean_nll_per_window": float(nll_n.mean()),
            "central_80": describe_intervals(total_intervals, n),
        },
        "allocation_mean_fixed": True,
        "allocation_concentration": kappa,
        "full_window_nll": {label: float(loss.mean()) for label, loss in zip(names, vec)},
        "full_window_nll_gain": paired(delta),
        "top5_all_pitch": {
            "target": "Actual count at the five named player-zone cells over the whole pitch. Both models predict expected count E[N|H]*sum(top five probabilities).",
            "observed_mean_count": float(y.mean()),
            "common_forecast_mean_count": float((mu * q).mean()),
        },
    }
    row = example["row"]
    game, team, minute = example["key"]
    roster = pd.read_parquet(
        a.data / "onpitch.parquet",
        columns=["match_id", "team_id", "player_id", "start", "sub_end", "card_period", "card_sec"],
    )
    active = active_at(roster[(roster.match_id == game) & (roster.team_id == team)], minute)
    player_ids = np.sort(active.player_id.to_numpy())
    assert len(player_ids) == example["named_count"]
    out["first_scoring_example"] = {
        "selection": "First scored match by chronological order, 15th minute, lowest team ID.",
        "match_id": int(game),
        "team_id": int(team),
        "minute": int(minute),
        "five_player_id_and_zone": [[int(player_ids[v // 9]), int(v % 9)] for v in example["places"]],
        "forecast_mean_total": float(mu[row]),
        "forecast_mean_count_in_shortlist": float(mu[row] * q[row]),
        "issued_central80_for_shortlist": {
            lab: projection[row, j, :2].astype(int).tolist() for j, lab in enumerate(names)
        },
        "realized_total": int(n[row]),
        "realized_count_in_shortlist": int(y[row]),
    }
    top = out["top5_all_pitch"]
    for j, lab in enumerate(names):
        v = projection[:, j]
        top[lab] = {**describe_intervals(v[:, :2], y), "mean_log_score_loss": float(v[:, 2].mean())}
    top["interval_score_gain"] = paired(
        interval_score(*projection[:, 0, :2].T, y) - interval_score(*projection[:, 1, :2].T, y)
    )
    top["log_score_gain"] = paired(projection[:, 0, 2] - projection[:, 1, 2])
    np.testing.assert_allclose(
        out["full_window_nll_gain"]["mean_improvement"],
        previous["held"]["window_nll_gain_nats"]["mean"],
        atol=1e-10,
    )
    assert int(n.sum()) == previous["held"]["actions"]
    a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "gate", "joint", "conditional", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())

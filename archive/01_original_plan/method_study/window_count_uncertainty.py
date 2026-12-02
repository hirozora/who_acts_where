"""Score conditional distributions of the full count vector at a frozen English player-zone mean."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import binom, betabinom

from gate_lanes import frozen_gate_lanes, historical_lanes, panel
from window_joint import add_rates_and_other


def window_vectors(data, gate, settings):
    meta, arrays, _ = panel(data)
    history = historical_lanes(data, meta)
    active = meta.active.to_numpy()
    rows = meta.loc[active].reset_index(drop=True)
    x = arrays["hist"][active]
    target = arrays["outcome"][active]
    p = arrays["entire"][active] + settings["z_prior"][1] * arrays["role"][active]
    p /= p.sum(1, keepdims=True)
    lanes = frozen_gate_lanes(p, x, history[active], rows.role.to_numpy(), gate, "lane_gate")
    depth = (x + 64 * p).reshape(-1, 3, 3)
    depth /= depth.sum(1, keepdims=True)
    zones = (depth * lanes[:, None]).reshape(-1, 9)
    rates, outside, _ = add_rates_and_other(meta, data)
    for key, group in rows.groupby(["game", "team", "cut"], sort=False):
        ix = group.index.to_numpy()
        ro, other_z, other_counts, total = outside[key]
        count, minutes, role_rate, exposure = np.array([rates[(*key, i)] for i in group.player]).T
        pre_k, live_k = settings["actor_history_prior_minutes"], settings["actor_live_prior_minutes"]
        pre_rate = (count + pre_k * role_rate) / (minutes + pre_k)
        live_rate = (x[ix].sum(1) + live_k * pre_rate) / (exposure + live_k)
        actor = (1 - ro) * live_rate / live_rate.sum()
        mean = np.vstack((actor[:, None] * zones[ix], ro * other_z)).ravel()
        counts = np.vstack((target[ix], other_counts)).ravel().astype(int)
        np.testing.assert_allclose(mean.sum(), 1.0, rtol=0, atol=1e-12)
        assert (mean > 0).all() and counts.sum() == total
        yield int(group.order.iloc[0]), key, mean, counts


def score_args(mean, count):
    total = count.sum()
    # The exact DM-minus-multinomial log-probability ratio uses rising factorials;
    # log1p remains stable and gives exactly zero at the multinomial boundary.
    repeat = [np.arange(1, c) / prob for c, prob in zip(count, mean) if c > 1]
    factors = np.concatenate(repeat) if repeat else np.array([])
    denominator = np.arange(1, total)
    event_nll_sum = -(count @ np.log(mean))
    mult_nll = event_nll_sum - gammaln(total + 1) + gammaln(count + 1).sum()
    collision = (count @ (count - 1)) / (total * (total - 1)) if total >= 2 else np.nan
    # Equal probabilities at the cutoff are resolved deterministically by player/zone order.
    top_five = np.argsort(-mean[:-9], kind="stable")[:5]
    return (
        factors,
        denominator,
        mult_nll,
        event_nll_sum,
        total,
        collision,
        mean @ mean,
        mean[top_five].sum(),
        count[top_five].sum(),
    )


def improvement(data, rho):
    inv_k = rho / (1 - rho)
    return np.array([np.log1p(inv_k * f).sum() - np.log1p(inv_k * den).sum() for f, den, *_ in data])


def summarize(data, games, rho):
    gain = improvement(data, rho)
    mult, event, totals, observed, expected, q_short, y_short = np.array([r[2:] for r in data]).T
    games, map_ = np.unique(games, return_inverse=True)
    support = np.bincount(map_)
    assert (support == 4).all()
    boots = np.random.default_rng(20261201).multinomial(
        len(games), np.full(len(games), 1 / len(games)), 10000
    )

    def paired_mean(d):
        bs = boots @ np.bincount(map_, weights=d) / (boots @ support)
        return {"mean": float(d.mean()), "paired_match_95": np.quantile(bs, [0.025, 0.975]).tolist()}

    k = 1 / rho - 1 if rho else np.inf
    # One prespecified projection of the same vector forecast. This is conditional on n.
    intervals = {}
    for name, distribution in (
        ("multinomial", binom(totals, q_short)),
        (
            "dirichlet_multinomial",
            betabinom(totals, k * q_short, k * (1 - q_short)) if rho else binom(totals, q_short),
        ),
    ):
        lo, hi = distribution.ppf(0.10), distribution.ppf(0.90)
        intervals[name] = {
            "empirical_coverage": float(((lo <= y_short) & (y_short <= hi)).mean()),
            "mean_width_actions": float((hi - lo).mean()),
        }
    assert np.isfinite(observed).all()
    return {
        "matches": len(games),
        "team_windows": len(data),
        "actions": int(totals.sum()),
        "mean_window_nll_multinomial": float(mult.mean()),
        "mean_window_nll_dirichlet_multinomial": float((mult - gain).mean()),
        "window_nll_gain_nats": paired_mean(gain),
        "common_marginal_event_nll": float(event.sum() / totals.sum()),
        "mean_window_probability_two_distinct_action_slots_same_player_zone": {
            "observed": float(observed.mean()),
            "multinomial": float(expected.mean()),
            "dirichlet_multinomial": float((expected + rho * (1 - expected)).mean()),
            "observed_minus_multinomial": paired_mean(observed - expected),
        },
        "top5_named_full_pitch_count_conditional_central_80pct_interval": intervals,
    }


def main(a):
    trained = json.loads(a.gate.read_text())
    assert trained["fit_matches"] == 52 and trained["warmup_matches"] == 88
    settings = json.loads(a.joint.read_text())["choices"]
    assert settings["z_prior"] == ["entire", 20]
    calibration, held, calibration_ids, held_ids = [], [], [], []
    for order, (match, _, _), mean, counts in window_vectors(a.data, trained["calibration"]["trainable"], settings):
        if order < 88 + 52:
            continue
        val = score_args(mean, counts)
        if order < 199:
            calibration.append(val)
            calibration_ids.append(match)
        else:
            held.append(val)
            held_ids.append(match)
    assert len(calibration) == 59 * 4 and len(held) == 67 * 4
    assert set(calibration_ids).isdisjoint(held_ids)
    optimum = minimize_scalar(
        lambda rho: -improvement(calibration, rho).sum(),
        bounds=(0, 1 - 1e-7),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert optimum.success
    rho = float(optimum.x) if optimum.fun < 0.0 else 0.0
    result = {
        "design": "England_train 266 games only; first 88 warmup, 52 fit the frozen calendar lane gate, next 59 fit one common dispersion parameter at fixed mean, final reused 67 for evaluation. Window score gives both teams and both team windows equal weight. At minute 15/30 forecasts define P(C | H,N=n) for every n; the realized total n indexes the conditional score only. The fixed mean and common roster/OTHER match prior forecasts. No volume model fitted. The historical hyperparameter recipes were previously developed on this dataset.",
        "inputs": {k: str(getattr(a, k)) for k in ("data", "gate", "joint")},
        "rho_intrawindow": rho,
        "concentration": (1 / rho - 1) if rho else None,
        "calibration_windows": len(calibration),
        "calibration_matches": len(set(calibration_ids)),
        "null": "independent multinomial draws at the same cell probabilities, rho=0",
        "held": summarize(held, held_ids, rho),
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "gate", "joint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())

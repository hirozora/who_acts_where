"""Mechanism controls and joint player-zone evaluation for the lane-wise adaptive update."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from gate_lanes import (estimate, frozen_gate_lanes, gate_features, gate_prediction, historical_lanes,
                        own_template, panel, standardize)
from window_axis_shrinkage import evaluate_zone_maps, two_marginal_z


def linear_design(x, prior, counts):
    fixed = (counts + 10 * prior) / (counts.sum(-1, keepdims=True) + 10)
    # Retain the fixed model as the zero-coefficient fit. Features change the
    # current log-odds update, so the common player covariates affect rankings.
    return np.log(fixed), np.log(fixed / prior)[..., None] * x


def fit_linear(x, prior, counts, y, penalty):
    offset, design = linear_design(x, prior, counts)
    n = y.sum()
    def loss(w):
        logits = offset + design @ w
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        value = -(y * logp).sum() / n + .5 * penalty * (w[1:] @ w[1:])
        residual = np.exp(logp) * y.sum(1, keepdims=True) - y
        grad = np.einsum("nt,ntd->d", residual, design) / n
        grad[1:] += penalty * w[1:]
        return value, grad
    r = minimize(loss, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                 options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 350})
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def fit_control(raw, names, p, counts, y, fit, validate, cal, loglinear):
    def predict(w, x, mean, n):
        if loglinear:
            offset, design = linear_design(x, mean, n)
            return softmax(offset + design @ w, axis=1)
        return gate_prediction(w, x, mean, n)[0]
    train = fit_linear if loglinear else estimate
    xt, _, _ = standardize(raw, fit)
    losses = {}
    for penalty in (0.0001, 0.001, 0.01, 0.1):
        w = train(xt[fit], p[fit], counts[fit], y[fit], penalty)
        prob = predict(w, xt[validate], p[validate], counts[validate])
        losses[penalty] = float(-(y[validate] * np.log(prob)).sum()/y[validate].sum())
    penalty = min(losses, key=losses.get)
    x, centers, scales = standardize(raw, cal)
    w = train(x[cal], p[cal], counts[cal], y[cal], penalty)
    config = {"features": names, "centers": centers.tolist(), "scales": scales.tolist(),
              "weights_with_intercept": w.tolist(), "penalty": penalty, "validation_lane_nll": losses}
    return predict(w, x, p, counts), config


def run(args):
    gate = json.loads(args.gate.read_text())["calibration"]["trainable"]
    old_template = json.loads(args.template.read_text())["fitted_on_middle_111"]["own_match"]
    archived = json.loads(args.joint.read_text())
    old_axis = json.loads(args.axis.read_text())
    meta, a, _ = panel(args.data)
    h = historical_lanes(args.data, meta)
    np.testing.assert_allclose(h.sum(1), a["entire"].reshape(-1, 3, 3).sum(1))
    assert not h[:, 0].any()
    prior9 = a["entire"] + 20 * a["role"]
    prior9 /= prior9.sum(1, keepdims=True)
    recent9 = a["hist"]
    role = meta.role.to_numpy()
    p = prior9.reshape(-1, 3, 3).sum(1)
    counts = recent9.reshape(-1, 3, 3).sum(1)
    labels = a["outcome"].reshape(-1, 3, 3).sum(1)
    cal = meta.block.eq("cal").to_numpy()
    dates = pd.read_parquet(args.data / "actions.parquet", columns=["kickoff", "match_id"]).drop_duplicates()
    day = meta.game.map(dates.set_index("match_id").kickoff // 86400).to_numpy()
    cutoff_day = day[meta.order.eq(88 + 74)][0]
    fit, val = cal & (day < cutoff_day), cal & (day >= cutoff_day)
    assert meta.order[fit].nunique() == 72 and meta.order[val].nunique() == 39
    lateral = {"lane_gate": frozen_gate_lanes(prior9, recent9, h, role, gate, "lane_gate"),
               "player_gate": frozen_gate_lanes(prior9, recent9, h, role, gate, "player_gate"),
               "own_match_history": own_template(p, counts, h, a["role"].reshape(-1, 3, 3).sum(1),
                                                 old_template)}
    raw, names = gate_features(prior9, recent9, h, role)["lane_gate"]
    # Accumulated personal history remains available even without individual match summaries.
    removed = {"no_match_dispersion": {"log_historical_match_count", "historical_central_sd",
                                       "historical_wing_contrast_sd", "historical_lane_sd"},
               "no_live_disagreement": {"absolute_live_central_shift", "absolute_live_wing_contrast_shift",
                                        "absolute_live_depth_shift", "live_minus_pregame_lane"},
               "linear_logit": set()}
    configs = {}
    for key, drop in removed.items():
        assert drop.issubset(names)
        idx = [i for i, name in enumerate(names) if name not in drop]
        lateral[key], configs[key] = fit_control(raw[..., idx], [names[i] for i in idx], p, counts, labels,
                                                fit, val, cal, loglinear=(key == "linear_logit"))
    strength = old_axis["choices"]["two_marginal"]
    depth = (recent9 + 64 * prior9).reshape(-1, 3, 3)
    depth /= depth.sum(1, keepdims=True)
    active = meta.active.to_numpy()
    models = {name: (depth * prob[:, None, :]).reshape(-1, 9)[active] for name, prob in lateral.items()}
    models["two_marginal"] = two_marginal_z(prior9[active], recent9[active], strength["lane"], strength["depth"])
    # Verify the portable full gates recover their previously issued English scores.
    scored = meta.block.eq("score").to_numpy()
    target = a["outcome"][scored]
    named_nll = {}
    for name, z in models.items():
        y = a["outcome"][active][scored[active]]
        named_nll[name] = float(-(y * np.log(z[scored[active]])).sum() / y.sum())
    archived_np = json.loads(args.gate.read_text())["score"]["zone_nll"]
    assert int(target.sum()) == 24130
    for key in ("lane_gate", "player_gate", "own_match_history"):
        np.testing.assert_allclose(named_nll[key], archived_np[key], atol=1e-12, rtol=0)
    pairs = [("lane_gate", other) for other in (
        "two_marginal", "own_match_history", "player_gate", "no_match_dispersion",
        "no_live_disagreement", "linear_logit")]
    pairs += [("linear_logit", "two_marginal"), ("no_match_dispersion", "own_match_history")]
    assessment = evaluate_zone_maps(meta, a, args.data, archived, models, pairs)
    np.testing.assert_allclose(assessment["scores"]["two_marginal"]["joint_nll"],
                               old_axis["scores"]["two_marginal"]["joint_nll"], atol=1e-12, rtol=0)
    summary = {"inputs": {k: str(v) for k, v in vars(args).items() if k != "out"},
               "design": "The same 88/111/67 England_train split. Minute 15 and 30, most recent 15 minutes, 2 s delivery embargo. In every joint model the actor/OTHER probabilities and the OTHER location distribution are frozen. All gate and template ablations share K=64 depth. The two-marginal benchmark retains its English calibration selection.",
               "mechanisms": {"no_match_dispersion": "Refitted lane gate with only aggregate player history. It retains all cumulative personal and role prior information, but contains no count of previous matches and no feature requiring separate match profiles.",
                              "no_live_disagreement": "Refitted lane gate can see current touch count. All observed lane counts still update the forecast, while the gate cannot condition its shrinkage coefficients on current spatial departures from the historical mean.",
                              "linear_logit": "Same shared covariates, symmetry, 19 coefficients, and regularization grid. Instead of adapting pseudocounts, freely scale the fixed online update in log space, normalized with softmax. logit_j = log fixed_j + (x_j * beta) log(fixed_j/prior_j).",
                              "training": "Select ridge strength on strictly later 39 games after fitting on 72, refit coefficients on 111, then score on one previously used exploratory 67-match block. Each of the three new fits uses the same four choices."},
               "fitted": configs, "named_conditional_zone_nll": named_nll,
               "intervals": "Pointwise paired percentile bootstrap on 5000 match resamples. Top-5 values are fractions. The attacking-third denominator contains every attacking-third action, including OTHER.",
               **assessment}
    args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "gate", "template", "axis", "joint", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())

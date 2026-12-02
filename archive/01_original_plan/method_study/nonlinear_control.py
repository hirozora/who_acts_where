"""A pre-specified nonlinear challenger on the previously examined English 67-game block."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from calendar_gate_fits import calendar_training_rows
from gate_ablations import fit_linear, linear_design
from gate_lanes import frozen_gate_lanes, gate_features, historical_lanes, panel, standardize
from window_axis_shrinkage import evaluate_zone_maps


WIDTH = 8
SEED = 20261201
MAX_ITER = 240
PENALTIES = (0.0001, 0.001, 0.01, 0.1)


def split_weights(weights, d):
    return weights[:d], weights[d:-WIDTH].reshape(d, WIDTH), weights[-WIDTH:]


def logits(weights, x, offset, change):
    skip, hidden, output = split_weights(weights, x.shape[-1])
    activation = np.tanh(x @ hidden)
    return offset + change * (x @ skip + activation @ output), activation


def log_terms(p, counts):
    fixed = (counts + 10 * p) / (counts.sum(1, keepdims=True) + 10)
    return np.log(fixed), np.log(fixed / p)


def frozen_nonlinear(prior9, recent9, historical, roles, cfg):
    """Replay one frozen English fit from nonlinear_control.json and return N-by-3 lane probabilities."""
    raw, names = gate_features(prior9, recent9, historical, roles)["lane_gate"]
    assert names == cfg["features"] and cfg["hidden_width"] == WIDTH
    scaled = (raw - np.asarray(cfg["centers"])) / np.asarray(cfg["scales"])
    x = np.concatenate([np.ones_like(scaled[..., :1]), scaled], axis=-1)
    p, counts = [v.reshape(-1, 3, 3).sum(1) for v in (prior9, recent9)]
    offset, change = log_terms(p, counts)
    scores, _ = logits(np.asarray(cfg["weights"]), x, offset, change)
    return softmax(scores, axis=1)


def fit_model(x, p, counts, labels, penalty):
    offset, change = log_terms(p, counts)
    d, total = x.shape[-1], labels.sum()
    linear = fit_linear(x, p, counts, labels, penalty)
    rng = np.random.default_rng(SEED)
    hidden = rng.normal(0., 1/np.sqrt(d), size=(d, WIDTH))
    hidden[0] = 0.
    start = np.r_[linear, hidden.ravel(), np.zeros(WIDTH)]
    # The zero-output hidden layer exactly recovers the matched linear fit.
    ref_offset, ref_design = linear_design(x, p, counts)
    np.testing.assert_allclose(logits(start, x, offset, change)[0], ref_offset + ref_design @ linear,
                               atol=1e-12, rtol=0)

    def objective(w):
        score, act = logits(w, x, offset, change)
        logp = score - logsumexp(score, axis=1, keepdims=True)
        grad_out = (np.exp(logp) * labels.sum(1, keepdims=True) - labels) * change / total
        skip, hidden, output = split_weights(w, d)
        grad_skip = np.einsum("nt,ntd->d", grad_out, x)
        grad_hidden = x.reshape(-1, d).T @ ((grad_out[..., None] * (1-act**2))
                                            .reshape(-1, WIDTH) * output)
        grad_output = np.einsum("nt,nth->h", grad_out, act)
        # The constant feature supplies intercepts for both the skip and the hidden units.
        cost = .5 * penalty * ((skip[1:] ** 2).sum() + (hidden[1:] ** 2).sum() + (output**2).sum())
        grad_skip[1:] += penalty * skip[1:]
        grad_hidden[1:] += penalty * hidden[1:]
        grad_output += penalty * output
        return float(-(labels * logp).sum()/total + cost), np.r_[grad_skip, grad_hidden.ravel(), grad_output]
    result = minimize(objective, start, jac=True, method="L-BFGS-B",
                      options={"maxiter": MAX_ITER, "gtol": 1e-8, "ftol": 1e-12})
    if not result.success and result.status != 1:
        raise RuntimeError(result.message)
    return result.x, {"steps": int(result.nit), "evaluations": int(result.nfev), "termination": str(result.message)}


def freeze_fit(raw, names, p, counts, y, fit, val, cal):
    xt, _, _ = standardize(raw, fit)
    offset, change = log_terms(p, counts)
    trials = {}
    for penalty in PENALTIES:
        w, stats = fit_model(xt[fit], p[fit], counts[fit], y[fit], penalty)
        pv = softmax(logits(w, xt[val], offset[val], change[val])[0], axis=1)
        trials[penalty] = {**stats, "validation_lane_nll": float(-(y[val]*np.log(pv)).sum()/y[val].sum())}
    penalty = min(trials, key=lambda k: trials[k]["validation_lane_nll"])
    x, centers, scales = standardize(raw, cal)
    w, stats = fit_model(x[cal], p[cal], counts[cal], y[cal], penalty)
    config = {"features": names, "centers": centers.tolist(), "scales": scales.tolist(), "weights": w.tolist(),
              "weight_order": "19 linear skip coefficients with intercept, followed by row-major 19-by-8 hidden weights (first row bias), followed by 8 hidden output weights",
              "hidden_width": WIDTH, "seed": SEED, "selected_penalty": penalty,
              "validation_trials": trials, "refit_optimizer": stats}
    return config, softmax(logits(w, x, offset, change)[0], axis=1)


def run(args):
    meta, a, _ = panel(args.data)
    h = historical_lanes(args.data, meta)
    np.testing.assert_allclose(h.sum(1), a["entire"].reshape(-1, 3, 3).sum(1))
    prior9 = a["entire"] + 20 * a["role"]
    prior9 /= prior9.sum(1, keepdims=True)
    recent9 = a["hist"]
    roles = meta.role.to_numpy()
    raw, names = gate_features(prior9, recent9, h, roles)["lane_gate"]
    p, counts, y = [v.reshape(-1, 3, 3).sum(1) for v in (prior9, recent9, a["outcome"])]
    cal = meta.block.eq("cal").to_numpy()
    dates = pd.read_parquet(args.data / "actions.parquet", columns=["kickoff", "match_id"]).drop_duplicates()
    day = meta.game.map(dates.set_index("match_id").kickoff // 86400).to_numpy()
    first_validation = day[meta.order.eq(88 + 74)][0]
    fit, val = cal & (day < first_validation), cal & (day >= first_validation)
    assert meta.order[fit].nunique() == 72 and meta.order[val].nunique() == 39
    offset, change = log_terms(p, counts)
    full_config, reference = freeze_fit(raw, names, p, counts, y, fit, val, cal)
    full_config.update(inner_fit_games=72, inner_val_games=39, refit_games=111, latest_fit_date_utc="2017-12-27")
    lane = {"nonlinear_logit": frozen_nonlinear(prior9, recent9, h, roles, full_config)}
    np.testing.assert_allclose(lane["nonlinear_logit"], reference, atol=1e-12, rtol=0)
    early_raw, early_names, early_p, early_c, early_y, early_fit, dates = calendar_training_rows(args.data)
    early_config, _ = freeze_fit(early_raw, early_names, early_p, early_c, early_y, early_fit, ~early_fit,
                                 np.ones(len(dates), dtype=bool))
    early_config.update(inner_fit_games=33, inner_val_games=19, refit_games=52, latest_fit_date_utc=max(dates))
    source_gate = json.loads(args.gate.read_text())["calibration"]["trainable"]
    lane["lane_gate"] = frozen_gate_lanes(prior9, recent9, h, roles, source_gate, "lane_gate")
    old_linear = json.loads(args.linear.read_text())["fitted"]["linear_logit"]
    assert old_linear["features"] == names
    xs = (raw - np.asarray(old_linear["centers"])) / np.asarray(old_linear["scales"])
    xs = np.concatenate([np.ones_like(xs[..., :1]), xs], axis=-1)
    lane["linear_logit"] = softmax(offset + change * (xs @ np.array(old_linear["weights_with_intercept"])), axis=1)
    empty = counts.sum(1) == 0
    for prob in lane.values():
        np.testing.assert_allclose(prob[empty], p[empty], atol=1e-12, rtol=0)
    depth = (recent9 + 64 * prior9).reshape(-1, 3, 3)
    depth /= depth.sum(1, keepdims=True)
    active = meta.active.to_numpy()
    zones = {k: (v[:, None, :] * depth).reshape(-1,9)[active] for k,v in lane.items()}
    archived = json.loads(args.joint.read_text())
    comparisons = [("lane_gate", "nonlinear_logit"), ("nonlinear_logit", "linear_logit")]
    report = evaluate_zone_maps(meta, a, args.data, archived, zones, comparisons)
    held = meta.block[active].eq("score").to_numpy()
    y_held = a["outcome"][active][held]
    named = {k: float(-(y_held*np.log(v[held])).sum()/y_held.sum()) for k,v in zones.items()}
    games, index = np.unique(meta.game[active].to_numpy()[held], return_inverse=True)
    support = np.bincount(index, weights=y_held.sum(1))
    boot = np.random.default_rng(19122026).multinomial(len(games), np.full(len(games), 1/len(games)), 5000)
    named_differences = {}
    for new, old in comparisons:
        diff = np.bincount(index, weights=(y_held * np.log(zones[new][held] / zones[old][held])).sum(1))
        ci = np.quantile((boot @ diff) / (boot @ support), [.025, .975])
        named_differences[new + "_vs_" + old] = {"gain": float(diff.sum()/support.sum()), "pair95": ci.tolist()}
    for k in ("lane_gate", "linear_logit"):
        target = json.loads(args.linear.read_text())["named_conditional_zone_nll"][k]
        np.testing.assert_allclose(named[k], target, atol=1e-12, rtol=0)
    report.update({"inputs": {k:str(v) for k,v in vars(args).items() if k != "out"},
                   "design": "England_train only; reused 67-match exploratory block. Fixed actor/OTHER and K_depth=64. Same symmetric lane features, zero evidence returns identical pregame forecast. Same fixed logit offset and multiplicative evidence term as linear_logit. The shared lane-wise function is its linear skip plus a single width-8 tanh layer, initialized at the calibrated linear fit with hidden output zero.",
                   "training": {"inner_fit_matches": 72, "inner_validation_matches": 39, "refit_matches": 111,
                                "weights_including_biases": len(full_config["weights"]), "width": WIDTH, "seed": SEED,
                                "optimizer": "Full-batch L-BFGS-B, same initialization rule per candidate, at most 240 steps per nonlinear optimization, one seed. Select the ridge penalty on validation NLL, refit once on all 111, score the 67-game block after selection.",
                                "trials": full_config["validation_trials"], "selected_penalty": full_config["selected_penalty"],
                                "refit": full_config["refit_optimizer"]},
                   "frozen_fits": {"england_111": full_config, "england_calendar_52": early_config},
                   "conditional_named_action_count": int(y_held.sum()), "conditional_named_zone_nll": named,
                   "conditional_named_zone_improvements": named_differences})
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "gate", "linear", "joint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

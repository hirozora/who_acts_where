"""Compare supervised adaptive lane shrinkage against historical match templates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teammate_histories import historical_lanes, log_predictive
from window_roles import panel


def gate_features(prior9, recent9, historical, roles):
    """Use left–right symmetric quantities; the category-wise gate also sees its lane."""
    p9 = prior9.reshape(-1, 3, 3)
    r9 = recent9.reshape(-1, 3, 3)
    p, r = p9.sum(1), r9.sum(1)
    n = r.sum(-1, keepdims=True)
    recent = (r + 2 * p) / (n + 2)
    n_hist = historical.sum(-1)
    n_games = (n_hist > 0).sum(1)
    weight = n_hist / np.maximum(n_hist.sum(1, keepdims=True), 1)
    # Mild smoothing prevents one-action matches overstating cross-match variation.
    profile = (historical + 5 * p[:, None, :]) / (n_hist[..., None] + 5)
    variance = (weight[..., None] * (profile - p[:, None, :]) ** 2).sum(1)
    contrast = profile[:, :, 0] - profile[:, :, 2]
    contrast_var = (weight * (contrast - (p[:, :1] - p[:, 2:])) ** 2).sum(1)
    names = ["log_current_count", "log_historical_match_count", "log_historical_action_count",
             "pregame_central_probability", "pregame_lateral_asymmetry", "pregame_mean_depth",
             "absolute_live_central_shift", "absolute_live_wing_contrast_shift",
             "absolute_live_depth_shift", "historical_central_sd", "historical_wing_contrast_sd"]
    depth = p9.sum(2) @ np.arange(3)
    recent_depth = (r9.sum(2) @ np.arange(3) + 2 * depth) / (n[:, 0] + 2)
    common = [np.log1p(n[:, 0]), np.log1p(n_games), np.log1p(n_hist.sum(1)), p[:, 1],
              abs(p[:, 0] - p[:, 2]), depth, abs(recent[:, 1] - p[:, 1]),
              abs((recent[:, 0] - recent[:, 2]) - (p[:, 0] - p[:, 2])),
              abs(recent_depth - depth), np.sqrt(variance[:, 1]), np.sqrt(contrast_var)]
    for role in ("DF", "GK", "FW"):
        names.append("role_" + role)
        common.append((roles == role).astype(float))
    common = np.stack(common, axis=-1)[:, None, :]
    specific_names = ["is_central", "pregame_lane_probability", "live_minus_pregame_lane",
                      "historical_lane_sd"]
    specific = np.stack([np.broadcast_to([0., 1., 0.], p.shape), p, recent - p,
                         np.sqrt(variance)], axis=-1)
    return {"player_gate": (common, names),
            "lane_gate": (np.concatenate([np.repeat(common, 3, axis=1), specific], axis=-1),
                          names + specific_names)}


def standardize(x, fit):
    sample = x[fit].reshape(-1, x.shape[-1])
    mu, scale = sample.mean(0), sample.std(0)
    scale = np.where(scale > 1e-8, scale, 1.)
    return np.concatenate([np.ones_like(x[..., :1]), (x - mu) / scale], axis=-1), mu, scale


def gate_prediction(w, x, prior, counts):
    # log K saturates smoothly at log(10) +/- 5, to bound fits on sparse players.
    z = np.tanh((x @ w) / 5.)
    k = 10. * np.exp(5. * z)
    n = counts.sum(-1, keepdims=True)
    raw = (counts + k * prior) / (n + k)
    return raw / raw.sum(-1, keepdims=True), (1 - z*z) * k / (n + k) * (prior - raw) / raw


def frozen_gate_lanes(prior9, recent9, historical, roles, fitted, model):
    """Predict the normalized N-by-3 lane probabilities, using serialized source coefficients.

    historical is N-by-K-by-3, earlier-date counts in each player/team match's
    first 45 minutes; omit role pseudocounts and pad missing matches with zeros.
    fitted is the calibration.trainable mapping in gate_lanes.json.
    """
    raw, names = gate_features(prior9, recent9, historical, roles)[model]
    cfg = fitted[model]
    assert names == cfg["features"]
    scaled = (raw - np.asarray(cfg["centers"])) / np.asarray(cfg["scales"])
    x = np.concatenate([np.ones_like(scaled[..., :1]), scaled], axis=-1)
    p = prior9.reshape(-1, 3, 3).sum(1)
    r = recent9.reshape(-1, 3, 3).sum(1)
    return gate_prediction(np.asarray(cfg["weights_with_intercept"]), x, p, r)[0]


def estimate(x, prior, counts, label, penalty):
    total = label.sum()
    def objective(w):
        p, dlograw = gate_prediction(w, x, prior, counts)
        value = -(label * np.log(p)).sum() / total + .5 * penalty * (w[1:] @ w[1:])
        residual = (p * label.sum(-1, keepdims=True) - label) * dlograw
        if x.shape[1] == 1:
            residual = residual.sum(-1, keepdims=True)
        gradient = np.einsum("nt,ntd->d", residual, x) / total
        gradient[1:] += penalty * w[1:]
        return value, gradient
    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 350, "ftol": 1e-12, "gtol": 1e-8})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def own_template(prior, counts, historical, role, settings):
    case_counts = historical.copy()
    case_counts[:, 0] = 20 * role
    mass = case_counts.sum(-1)
    valid = mass > 0
    regularizer = settings["shrink"] * valid
    regularizer[:, 0] = 0
    mass += regularizer
    case = (case_counts + regularizer[..., None] * prior[:, None]) / np.maximum(mass, 1e-12)[..., None]
    case = np.where(valid[..., None], case, prior[:, None])
    np.testing.assert_allclose((mass[..., None] * case).sum(1) / mass.sum(1, keepdims=True), prior)
    evidence = log_predictive(case, counts, settings["strength"])
    log_weights = np.full_like(mass, -np.inf)
    np.log(mass, out=log_weights, where=valid)
    weights = softmax(log_weights + settings["evidence_weight"] * evidence, axis=1)
    return (counts + settings["strength"] * (weights[..., None] * case).sum(1)) / (
        counts.sum(1, keepdims=True) + settings["strength"])


def run(data, template_settings, out):
    calibration = json.loads(template_settings.read_text())["fitted_on_middle_111"]
    meta, a, _ = panel(data)
    y9 = a["outcome"].reshape(-1, 3, 3)
    prior9 = a["entire"] + 20 * a["role"]
    prior9 /= prior9.sum(1, keepdims=True)
    pri = prior9.reshape(-1, 3, 3).sum(1)
    counts = a["hist"].reshape(-1, 3, 3).sum(1)
    labels = y9.sum(1)
    h = historical_lanes(data, meta)
    np.testing.assert_allclose(h.sum(1), a["entire"].reshape(-1, 3, 3).sum(1))
    assert np.all(h[:, 0] == 0)
    features = gate_features(prior9, a["hist"], h, meta.role.to_numpy())
    dates = pd.read_parquet(data / "actions.parquet", columns=["match_id", "kickoff"]).drop_duplicates()
    day = meta.game.map((dates.set_index("match_id").kickoff // 86400)).to_numpy()
    cal = meta.block.eq("cal").to_numpy()
    score = meta.block.eq("score").to_numpy()
    cutoff = day[meta.order.eq(88 + 74)][0]
    fit, validate = cal & (day < cutoff), cal & (day >= cutoff)
    assert np.unique(meta.order[cal]).size == 111 and np.unique(meta.order[score]).size == 67
    assert set(meta.role[cal].unique()) == {"DF", "GK", "FW", "MD"}
    predictions = {"fixed_axis": (counts + 10 * pri) / (counts.sum(1, keepdims=True) + 10),
                   "own_match_history": own_template(pri, counts, h, a["role"].reshape(-1, 3, 3).sum(1),
                                                     calibration["own_match"])}
    details = {}
    for name, (raw, names) in features.items():
        xt, _, _ = standardize(raw, fit)
        criterion = {}
        for penalty in (0.0001, 0.001, 0.01, 0.1):
            w = estimate(xt[fit], pri[fit], counts[fit], labels[fit], penalty)
            pv, _ = gate_prediction(w, xt[validate], pri[validate], counts[validate])
            criterion[penalty] = float(-(labels[validate] * np.log(pv)).sum() / labels[validate].sum())
        penalty = min(criterion, key=criterion.get)
        x, mu, scale = standardize(raw, cal)
        w = estimate(x[cal], pri[cal], counts[cal], labels[cal], penalty)
        predictions[name], _ = gate_prediction(w, x, pri, counts)
        details[name] = {"penalty": penalty, "validation_lane_nll": criterion, "features": names,
                         "centers": mu.tolist(), "scales": scale.tolist(), "weights_with_intercept": w.tolist()}
    depth = (a["hist"] + 64 * prior9).reshape(-1, 3, 3)
    depth /= depth.sum(1, keepdims=True)
    matches = meta.order[score].to_numpy() - 199
    total = np.bincount(matches, weights=labels[score].sum(1), minlength=67)
    assert total.sum() == 24130 and np.all(total > 0)
    losses = {}
    for name, p in predictions.items():
        joint = (p[:, None, :] * depth)[score]
        np.testing.assert_allclose(joint.sum((1, 2)), 1.)
        losses[name] = np.bincount(matches, weights=-(np.log(joint) * y9[score]).sum((1, 2)), minlength=67)
    samples = np.random.default_rng(20261201).multinomial(67, np.full(67, 1 / 67), 5000)
    comparisons = {}
    for new, old in [("own_match_history", "fixed_axis"), ("player_gate", "fixed_axis"),
                     ("lane_gate", "fixed_axis"), ("own_match_history", "player_gate"),
                     ("own_match_history", "lane_gate"), ("lane_gate", "player_gate")]:
        gain = losses[old] - losses[new]
        ci = np.quantile((samples @ gain) / (samples @ total), [.025, .975])
        comparisons[new + "_over_" + old] = [float(gain.sum() / total.sum()), *ci.tolist()]
    report = {"inputs": {"english_data": str(data), "english_template_settings": str(template_settings)},
              "design": "England_train only. At minutes 15 and 30, use the most recent 15 minutes with a 2 s embargo to predict each known player's conditional 9-zone distribution over the next 15 minutes. Personal pregame history uses only previous UTC dates. Every model has identical depth conditional (K=64).",
              "supervised_gate": "A ridge-regularized log-concentration controls pooling of current lane counts with the historical mean. One gate has one concentration per player-window. A second shares coefficients but computes one concentration per transverse lane and renormalizes the three probabilities. Left/right reflections are symmetric. Role and summarized previous-game variability are included. Neither gate retains historical modes at prediction time.",
              "calibration": {"warmup_matches": 88, "total_calibration_matches": 111,
                              "inner_train_matches": int(meta.order[fit].nunique()),
                              "inner_validation_matches": int(meta.order[validate].nunique()),
                              "procedure": "Choose ridge penalty on chronological inner validation, with no same-day overlap. Refit all coefficients and standardization on all 111. Fixed feature design and both gate models evaluated on the reused 67-match block.",
                              "trainable": details, "frozen_template": calibration["own_match"]},
              "score": {"matches": 67, "conditional_named_actions": int(total.sum()),
                        "zone_nll": {k: float(v.sum() / total.sum()) for k, v in losses.items()},
                        "paired_gains_nats_pointwise_95": comparisons}}
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--template-settings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.template_settings, args.out)

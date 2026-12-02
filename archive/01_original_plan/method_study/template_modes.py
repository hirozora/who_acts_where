"""Test player-specific historical match templates for the 30–45 minute conditional origin forecast."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from within_match_windows import normalize, panel, zone_counts


def by_match_templates(actions_path, roster_path, meta, pregame_counts):
    """Line up the previous panel rows with their separate earlier-day match histograms."""
    events = pd.read_parquet(actions_path, columns=[
        "match_id", "kickoff", "period", "event_sec", "team_id", "player_id", "zone"])
    rosters = pd.read_parquet(roster_path, columns=[
        "match_id", "team_id", "player_id", "start", "sub_end", "card_period", "card_sec"])
    games = events[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"]).reset_index(drop=True)
    games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
    events_by_game = dict(tuple(events.loc[events.period == "1H"].groupby("match_id")))
    rosters_by_game = dict(tuple(rosters.groupby("match_id")))
    history, rows, row_keys = defaultdict(list), [], []
    for _, day in games.groupby("day", sort=True):
        updates = []
        for order, game in day.iterrows():
            frame, roster = events_by_game[game.match_id], rosters_by_game[game.match_id]
            keys = set(zip(roster.team_id, roster.player_id))
            t = frame.event_sec
            counts = zone_counts(frame.loc[t.between(0, 2700, inclusive="left")])
            updates.extend((key, c) for key, c in counts.items() if key in keys)
            if order < 88:
                continue
            visible = frame.loc[t.between(0, 898, inclusive="left") | t.between(900, 1798, inclusive="left")]
            active = roster.loc[(roster.start <= 30) & (roster.sub_end > 30)
                                & ~((roster.card_period == 0) & (roster.card_sec <= 1800))]
            on = set(zip(active.team_id, active.player_id))
            observed = set(zip(visible.team_id, visible.player_id)) & keys
            for key in sorted(on | observed):
                rows.append(list(history[key]))
                row_keys.append((order, key[0], key in on))
        for key, counts in updates:
            history[key].append(counts)
    assert row_keys == list(meta.itertuples(index=False, name=None))
    lengths = np.array([len(row) for row in rows])
    hist = np.zeros((len(meta), lengths.max() + 1, 9))
    # Before matching the common mean, index zero has the common zone distribution.
    for i, row in enumerate(rows):
        if row:
            hist[i, 1:len(row) + 1] = row
    np.testing.assert_allclose(hist.sum(1), pregame_counts)
    return hist, np.arange(hist.shape[1])[None, :] <= lengths[:, None], lengths


def side(p):
    return p.reshape(*p.shape[:-1], 3, 3).sum(-2)


def combine(depth_joint, lane_mass):
    cells = depth_joint.reshape(*depth_joint.shape[:-1], 3, 3)
    return (cells / cells.sum(-2, keepdims=True) * lane_mass[..., None, :]).reshape(depth_joint.shape)


def updated(p, observed, side_b, depth_b):
    return combine(observed + depth_b * p, normalize(side(observed + side_b * p)))


def dirichlet_log_evidence(counts, alpha):
    """Log integral of a categorical sequence likelihood, up to a template-independent constant."""
    return ((gammaln(alpha + counts) - gammaln(alpha)).sum(-1)
            + gammaln(alpha.sum(-1)) - gammaln((alpha + counts).sum(-1)))


def modes(history, valid, base, smoothing):
    raw = normalize(history + smoothing * base[:, None, :])
    # Start with equal mass per earlier match and generic atom. Keep the resulting
    # p(template | zone) and replace its zone marginal with the common base.
    joint = raw * valid[:, :, None]
    joint = joint / joint.sum(1, keepdims=True) * base[:, None]
    weights = joint.sum(-1)
    conditional = np.divide(joint, weights[..., None], out=raw.copy(), where=valid[..., None])
    np.testing.assert_allclose((weights[..., None] * conditional).sum(1), base, atol=1e-13)
    return conditional, weights


def mixture_predictions(history, valid, base, prefix, smoothing, temperatures, side_b, depth_b):
    component, weights = modes(history, valid, base, smoothing)
    observed = prefix[:, None, :]
    evidence = dirichlet_log_evidence(side(observed), side_b * side(component))
    # Independent depth distributions for the three lateral bands.
    by_lane = observed.reshape(-1, 1, 3, 3).swapaxes(-1, -2)
    prior_depth = depth_b * component.reshape(*component.shape[:2], 3, 3).swapaxes(-1, -2)
    evidence += dirichlet_log_evidence(by_lane, prior_depth).sum(-1)
    # A model that only selects among fixed profiles uses the ordinary multinomial likelihood.
    fixed_evidence = (observed * np.log(component)).sum(-1)
    prior = np.full_like(weights, -np.inf)
    np.log(weights, out=prior, where=valid)
    local = updated(component, observed, side_b, depth_b)
    out = {}
    for temperature in temperatures:
        for name, score, future in (("select_only", fixed_evidence, component),
                                    ("select_and_update", evidence, local)):
            scores = prior + temperature * score
            posterior = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
            pred = (posterior[..., None] * future).sum(1)
            np.testing.assert_allclose(pred.sum(-1), 1, atol=2e-12)
            out[name, temperature] = pred
    np.testing.assert_allclose(out["select_only", 0], base, atol=1e-13)
    return out


def main(actions_path, roster_path, output):
    meta, a, totals = panel(actions_path, roster_path)
    history, valid, lengths = by_match_templates(actions_path, roster_path, meta, a["pregame"])
    train = meta.order.to_numpy() < 199
    held = ~train
    prefix = a["early"] + a["recent"]
    target = a["future"]
    def cal_loss(p):
        return float(-(np.log(p[train]) * target[train]).sum() / target[train].sum())

    pre_b = min([5, 20, 50, 100, 200], key=lambda v: cal_loss(normalize(a["pregame"] + v * a["role"])))
    pre = normalize(a["pregame"] + pre_b * a["role"])
    groups = meta.groupby(["order", "team"]).ngroup().to_numpy()
    def others(x):
        totals = np.zeros((groups.max() + 1, 9))
        np.add.at(totals, groups, x)
        return totals[groups] - x

    seen = others(a["recent"])
    expected = others(a["recent"].sum(1, keepdims=True) * pre)
    ratio = np.ones_like(pre)
    has = seen.sum(1) > 0
    expected = normalize(expected[has])
    ratio[has] = normalize(seen[has] + 25 * expected) / expected
    gamma = min([0, 0.25, 0.5, 1], key=lambda g: cal_loss(normalize(pre * ratio**g)))
    base = normalize(pre * ratio**gamma)

    pseudocounts = [2, 5, 10, 20, 40, 80, 160, 320, 1000000]
    side_b = min(pseudocounts, key=lambda b: cal_loss(combine(base, side(normalize(prefix + b * base)))))
    depth_b = min(pseudocounts, key=lambda b: cal_loss(updated(base, prefix, side_b, b)))
    axis = updated(base, prefix, side_b, depth_b)
    model = {"common_prior": base, "single_axis": axis}
    smoothings, temperatures = [3, 10, 30, 90], [0, 0.25, 0.5, 1]
    best = {"select_only": (np.inf, None, None), "select_and_update": (np.inf, None, None)}
    for b in smoothings:
        forecasts = mixture_predictions(history[train], valid[train], base[train], prefix[train], b,
                                        temperatures, side_b, depth_b)
        for (name, temp), p in forecasts.items():
            nll = float(-(np.log(p) * target[train]).sum() / target[train].sum())
            if nll < best[name][0]:
                best[name] = (nll, b, temp)
    scores = {}
    for name, (_, b, temp) in best.items():
        pred = mixture_predictions(history, valid, base, prefix, b, sorted({0, temp}), side_b, depth_b)
        model[name] = pred[name, temp]
        if name == "select_and_update":
            model["fixed_weights_and_update"] = pred[name, 0]
    comparisons = [("select_only", "common_prior"), ("select_only", "single_axis"),
                   ("select_and_update", "single_axis"),
                   ("select_and_update", "fixed_weights_and_update"),
                   ("fixed_weights_and_update", "single_axis")]
    match_index = meta.order.to_numpy() - 199
    draws = np.random.default_rng(20261201).multinomial(67, np.full(67, 1/67), 10000)
    for name, sample in {"all": held, "at_least_five_previous_matches": held & (lengths >= 5)}.items():
        idx = match_index[sample]
        y = target[sample]
        def bymatch(x):
            return np.bincount(idx, weights=x, minlength=67)
        counts = bymatch(y.sum(1))
        assert np.all(counts > 0)
        total = counts.sum()
        terms = {label: -(y * np.log(p[sample])).sum(1) for label, p in model.items()}
        lane_terms = {label: -(side(y) * np.log(side(p[sample]))).sum(1) for label, p in model.items()}
        result = {}
        for new, old in comparisons:
            d = bymatch(terms[old] - terms[new])
            ds = bymatch(lane_terms[old] - lane_terms[new])
            limits = np.quantile((draws @ d) / (draws @ counts), [0.025, 0.975])
            result[new + "_over_" + old] = {"zone_nll_gain": float(d.sum() / total),
                "lane_contribution": float(ds.sum() / total), "depth_given_lane_contribution": float((d - ds).sum() / total),
                "paired_match_95": limits.tolist()}
        scores[name] = {"target_actions": int(total),
                        "players_with_target_summed_over_games": int((y.sum(1) > 0).sum()),
                        "nll": {k: float(v.sum() / total) for k, v in terms.items()}, "paired": result}
    report = {"input": {"actions": str(actions_path), "roster": str(roster_path)},
              "protocol": "England_train only. The first 88 matches initialize history, the next 111 calibrate parameters, and the last 67 provide exploratory scores. At minute 30 forecast the conditional zone of this player's eligible action in minutes 30–45.",
              "support": {"all_target_actions": totals[1], "scored_actions": int(target[held].sum())},
              "training": {"common_prior_player_shrinkage": pre_b, "common_prior_team_exponent": gamma,
                           "common_lane_shrinkage": side_b, "common_depth_shrinkage": depth_b,
                           "single_axis_calibration_nll": cal_loss(axis),
                           "templates": {k: {"calibration_nll": v[0], "previous_match_shrinkage": v[1],
                                             "prefix_likelihood_power": v[2]} for k, v in best.items()},
                           "calibration_grids": {"match_shrinkage": smoothings, "likelihood_power": temperatures}},
              "templates": "Same team and player; same first-half 0–45 min counts on earlier match dates as the single-axis model, one smoothed component per previous match with at least one observed action plus an ever-present common prior atom. The joint template-by-zone table is column-scaled to reproduce the exact single-axis zone marginal for every query.",
              "prefix": "Identical individual counts [0,898) and [900,1798). Timestamp order within the prefix is ignored. Only roster broad role is read, never postgame fine_role.",
              "models": {"single_axis": "From the common prior, update lateral bands and depth within band with separate calibration-fitted concentrations.",
                         "select_only": "Fixed historical profiles; prefix multinomial likelihood changes their posterior weights, with no direct update of component locations.",
                         "fixed_weights_and_update": "Update each component with the same lane and depth concentrations as single_axis, retain its pre-prefix mixture weights.",
                         "select_and_update": "Match-specific lane and three conditional-depth Dirichlet priors; posterior mixture weights via the prefix integrated likelihood; update the same within-component counts once within the hierarchical model. Power 1 gives the usual Bayesian update."},
              "results": scores}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actions", required=True, type=Path)
    p.add_argument("--roster", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    main(args.actions, args.roster, args.out)

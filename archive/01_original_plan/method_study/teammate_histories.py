"""Does matching the other players to the same historical team-game help predict lateral use?

Use the previous English 88/111/67 split. Score actual players' conditional zone
probabilities. Every active player receives a forecast before the target is read.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, softmax

from window_axis_shrinkage import evaluate_zone_maps, two_marginal_z
from window_roles import panel


def historical_lanes(data, meta):
    fields = ["match_id", "kickoff", "period", "event_sec", "team_id", "player_id", "zone"]
    events = pd.read_parquet(data / "actions.parquet", columns=fields)
    half = events[(events.period == "1H") & (events.event_sec < 2700)].copy()
    half["lane"] = half.zone % 3
    counts = half.groupby(["team_id", "match_id", "player_id", "lane"]).size().unstack(fill_value=0)
    history = {}
    for (team, match), table in counts.groupby(level=["team_id", "match_id"], sort=False):
        history[team, match] = {index[2]: value for index, value in zip(table.index, table.to_numpy())}
    games = events[["kickoff", "match_id"]].drop_duplicates().sort_values(["kickoff", "match_id"])
    by_team = half[["match_id", "team_id"]].drop_duplicates().groupby("match_id").team_id.apply(list)
    completed = defaultdict(list)
    past = {}
    for day, group in games.groupby(games.kickoff // 86400):
        additions = []
        for match in group.match_id:
            for team in by_team[match]:
                past[team, match] = list(completed[team])
                additions.append((team, match))
        for team, match in additions:
            completed[team].append(match)
    # The first column is reserved for the existing role pseudo-counts.
    result = np.zeros((len(meta), 1 + max(map(len, past.values())), 3))
    for i, row in enumerate(meta.itertuples()):
        for column, match in enumerate(past[row.team, row.game], start=1):
            values = history[row.team, match].get(row.player)
            if values is not None:
                result[i, column] = values
    return result


def log_predictive(priors, observed, strength):
    # The common multinomial coefficient and total concentration cancel in
    # comparisons between reference matches for the same player.
    alpha = strength * priors
    return (gammaln(alpha + observed[:, None, :]) - gammaln(alpha)).sum(-1)


def peer_evidence(log_ratio, available, groups):
    totals = np.zeros((groups.max() + 1, log_ratio.shape[1]))
    overlap = np.zeros_like(totals)
    np.add.at(totals, groups, log_ratio)
    np.add.at(overlap, groups, available)
    others = totals[groups] - log_ratio
    count = overlap[groups] - available
    return others / np.sqrt(np.maximum(1., count))


def run(data, reference, axes, out):
    archived = json.loads(reference.read_text())
    fitted_axes = json.loads(axes.read_text())["choices"]
    axis = fitted_axes["lane_first"]
    meta, arrays, _ = panel(data)
    y9 = arrays["outcome"].reshape(-1, 3, 3)
    n9 = arrays["hist"].reshape(-1, 3, 3)
    pre9 = (arrays["entire"] + 20 * arrays["role"]).reshape(-1, 3, 3)
    pre9 /= pre9.sum((1, 2), keepdims=True)
    mean = pre9.sum(1)
    recent = n9.sum(1)
    total = recent.sum(-1, keepdims=True)
    targets = y9.sum(1)
    cal = meta.block.eq("cal").to_numpy()
    scored = meta.block.eq("score").to_numpy()
    assert int(targets[scored].sum()) == 24130
    groups = meta.groupby(["team", "game", "cut"]).ngroup().to_numpy()
    history = historical_lanes(data, meta)
    np.testing.assert_allclose(history.sum(1), arrays["entire"].reshape(-1, 3, 3).sum(1))
    history[:, 0] = 20 * arrays["role"].reshape(-1, 3, 3).sum(1)
    counts = history.sum(-1)
    available = counts > 0

    strengths = [2, 5, 10, 20, 40, 80, 160]
    def lateral_nll(p):
        return -np.sum(targets[cal] * np.log(p[cal]))

    def update(p, s):
        return (recent + s * p) / (total + s)

    static_s = axis["marginal"]
    predictions = {"fixed_axis": update(mean, static_s)}
    # The within-lane longitudinal conditional is fixed across all competitors.
    def depth(s):
        value = n9 + s * pre9
        return value / value.sum(1, keepdims=True)
    depth_s = axis["within"]
    common_depth = depth(depth_s)

    # Fit a player's own historical mixture first. One pseudo-match preserves
    # exactly the original personal prior when no current evidence is supplied.
    best_loss = float("inf")
    for shrink in (5, 20, 60):
        regularizer = shrink * available
        regularizer[:, 0] = 0
        mass = counts + regularizer
        case = (history + regularizer[:, :, None] * mean[:, None]) / np.where(mass > 0, mass, 1)[:, :, None]
        case = np.where(available[:, :, None], case, mean[:, None])
        np.testing.assert_allclose((case * mass[:, :, None]).sum(1) / mass.sum(1, keepdims=True), mean)
        log_mass = np.log(np.where(available, mass, 1))
        log_mass[~available] = -np.inf
        for strength in strengths:
            relative = log_predictive(case, recent, strength) - log_predictive(mean[:, None], recent, strength)
            for own_weight in (0., .5, 1.):
                logits = log_mass + own_weight * relative
                condensed = (softmax(logits, axis=1)[:, :, None] * case).sum(1)
                prob = update(condensed, strength)
                loss = lateral_nll(prob)
                if loss < best_loss:
                    best_loss = loss
                    own = dict(shrink=shrink, strength=strength, evidence_weight=own_weight)
                    own_logits, own_case, own_ratios = logits, case, relative
                    own_initial_weights = softmax(log_mass, axis=1)
                    predictions["own_match_history"] = prob

    present = available & (total > 0)
    present[:, 0] = False
    other = peer_evidence(np.where(present, own_ratios, 0.), present, groups)
    def predict_with_teammates(weight):
        weights = softmax(own_logits + weight * other, axis=1)
        return update((weights[:, :, None] * own_case).sum(1), own["strength"])
    peer_weight = min((0., .125, .25, .5, 1.), key=lambda w: lateral_nll(predict_with_teammates(w)))
    predictions["shared_match_history"] = predict_with_teammates(peer_weight)
    # Compare a single prior with the same mean and total variance as the mixture.
    between = np.sum((own_case - mean[:, None]) ** 2, axis=-1)
    within = (1 - np.sum(own_case ** 2, axis=-1)) / (1 + own["strength"])
    variance = np.sum(own_initial_weights * (between + within), axis=1)
    equivalent = ((1 - np.sum(mean ** 2, axis=1)) / variance - 1)[:, None]
    history_spread = (own_initial_weights * between).sum(1) / (1 - np.sum(mean ** 2, axis=1))
    threshold = np.median(history_spread[cal & meta.active.to_numpy()])
    assert (equivalent > 0).all()
    scale = min((.5, .75, 1., 1.5, 2.), key=lambda v: lateral_nll(update(mean, equivalent * v)))
    predictions["matched_variance"] = update(mean, equivalent)
    predictions["calibrated_variance"] = update(mean, equivalent * scale)
    ll = {}
    nine = {}
    for key, lateral in predictions.items():
        probability = lateral[:, None, :] * common_depth
        np.testing.assert_allclose(probability.sum((1, 2)), np.ones(len(meta)))
        ll[key] = -(y9 * np.log(probability)).sum((1, 2))
        nine[key] = probability[meta.active.to_numpy()].reshape(-1, 9)
    symmetric = fitted_axes["two_marginal"]
    sym = two_marginal_z(pre9.reshape(-1, 9), n9.reshape(-1, 9), symmetric["lane"], symmetric["depth"])
    ll["two_marginal"] = -(y9.reshape(-1, 9) * np.log(sym)).sum(1)
    nine["two_marginal"] = sym[meta.active.to_numpy()]
    comparison_pairs = [
        ("calibrated_variance", "fixed_axis"), ("own_match_history", "fixed_axis"),
        ("own_match_history", "two_marginal"),
        ("own_match_history", "calibrated_variance"), ("own_match_history", "matched_variance"),
        ("shared_match_history", "own_match_history"),
    ]
    draws = np.random.default_rng(20261201).multinomial(67, np.full(67, 1 / 67), 5000)
    result = {}
    slices = {"all": scored, "at_most_four_past_actions": scored & (total[:, 0] <= 4),
              "lower_pregame_spread": scored & (history_spread <= threshold),
              "higher_pregame_spread": scored & (history_spread > threshold)}
    for label, mask in slices.items():
        matches = meta.loc[mask, "order"].to_numpy() - 199
        def by_game(values):
            return np.bincount(matches, weights=values[mask], minlength=67)
        denom = by_game(targets.sum(1))
        sums = {k: by_game(v) for k, v in ll.items()}
        comparisons = {}
        for new, old in comparison_pairs:
            gain = sums[old] - sums[new]
            comparisons[new + "_over_" + old] = [float(gain.sum() / denom.sum()),
                *np.quantile((draws @ gain) / (draws @ denom), [.025, .975]).tolist()]
        result[label] = {"events": int(denom.sum()), "zone_nll": {k: float(v.sum() / denom.sum()) for k, v in sums.items()},
                         "nll_improvements_pointwise95": comparisons}
    output = {"domain": "England_train, previously inspected 67 matches",
              "fitted_on_middle_111": {"flat_lane_strength": static_s, "depth_strength": depth_s,
                                      "own_match": own, "peer_weight": peer_weight, "variance_scale": scale,
                                      "pregame_spread_median": float(threshold)},
              "conditional_scores": result,
              "joint": evaluate_zone_maps(meta, arrays, data, archived, nine, comparison_pairs)}
    out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--axes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.reference, args.axes, args.out)

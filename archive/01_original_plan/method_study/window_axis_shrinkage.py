"""Nested depth/lane shrinkage for future team touches on the England training prefix."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from window_joint import add_rates_and_other, top5_credit
from window_roles import norm, panel

# The same pseudocounts are available to either level and axis ordering.
GRID = (
    1,
    2,
    3,
    5,
    7,
    10,
    14,
    17,
    20,
    24,
    28,
    36,
    48,
    64,
    96,
    144,
    216,
    324,
    486,
    729,
    np.inf,
)
METRICS = (
    "joint_nll",
    "zone_given_person_nll",
    "transverse_lane_given_person_nll",
    "depth_given_person_nll",
    "top5_all",
    "top5_attacking_third_named",
)


def label(k):
    return "infinity" if np.isinf(k) else k


def flat(prior, seen, k):
    return prior if np.isinf(k) else norm(k * prior + seen)


def ordered_parts(prior, seen, marginal_k, within_k, first_axis):
    # Zone = 3 * depth + lane. Shape below becomes (person, parent, child).
    p, c = [v.reshape(-1, 3, 3) for v in (prior, seen)]
    if first_axis == "lane":
        p, c = [v.swapaxes(1, 2) for v in (p, c)]
    pm = p.sum(2, keepdims=True)
    cm = c.sum(2, keepdims=True)
    marginal = (
        pm
        if np.isinf(marginal_k)
        else (cm + marginal_k * pm) / (cm.sum(1, keepdims=True) + marginal_k)
    )
    # The effective within-parent pseudocount is within_k times parent prior mass.
    conditional = (
        p / pm if np.isinf(within_k) else (c + within_k * p) / (cm + within_k * pm)
    )
    return marginal, conditional


def joint_z(prior, seen, marginal_k, within_k, first_axis):
    marginal, conditional = ordered_parts(prior, seen, marginal_k, within_k, first_axis)
    z = marginal * conditional
    return (z.swapaxes(1, 2) if first_axis == "lane" else z).reshape(-1, 9)


def tune(prior, seen, y, first_axis):
    # The conditional NLL of a named player is additive across levels, equivalent
    # to a full Cartesian-grid search on joint NLL with actor and OTHER frozen.
    observed = y.reshape(-1, 3, 3)
    if first_axis == "lane":
        observed = observed.swapaxes(1, 2)
    scores = []
    for k in GRID:
        m, c = ordered_parts(prior, seen, k, k, first_axis)
        scores.append(
            [
                -(observed.sum(2, keepdims=True) * np.log(m)).sum(),
                -(observed * np.log(c)).sum(),
            ]
        )
    scores = np.asarray(scores)
    i, j = np.argmin(scores, axis=0)
    return GRID[i], GRID[j]


def marginal_factor(prior3, seen3, k, collapse):
    pri = prior3.sum(collapse, keepdims=True)
    if np.isinf(k):
        return np.ones_like(pri)
    counts = seen3.sum(collapse, keepdims=True)
    n = counts.sum(axis=(1, 2), keepdims=True)
    return (counts + k * pri) / ((n + k) * pri)


def two_marginal_z(prior, seen, lane_k, depth_k):
    """Adjust both marginal odds on the same pregame table, retaining its association."""
    p, c = [v.reshape(-1, 3, 3) for v in (prior, seen)]
    lane_factor = marginal_factor(p, c, lane_k, collapse=1)
    depth_factor = marginal_factor(p, c, depth_k, collapse=2)
    return norm((p * lane_factor * depth_factor).reshape(-1, 9))


def tune_two_marginal(prior, seen, y):
    p, c = [v.reshape(-1, 3, 3) for v in (prior, seen)]
    lane = [marginal_factor(p, c, k, collapse=1) for k in GRID]
    depth = [marginal_factor(p, c, k, collapse=2) for k in GRID]
    losses = np.empty((len(GRID), len(GRID)))
    for i, l_factor in enumerate(lane):
        for j, d_factor in enumerate(depth):
            z = norm((p * l_factor * d_factor).reshape(-1, 9))
            losses[i, j] = -(y * np.log(z)).sum()
    i, j = np.unravel_index(losses.argmin(), losses.shape)
    return GRID[i], GRID[j]


def evaluate_zone_maps(meta, arr, data, archived, zone_maps, comparisons):
    """Score normalized, strictly positive named-player maps in meta[meta.active] row order.

    data is the England_train directory; archived is the decoded window_joint JSON.
    Each zone map must cover every active row in both the calibration and scoring blocks.
    comparisons lists (candidate, reference) model names. Final statistics use only
    the exploratory score block and match-level resampling.
    """
    cfg = archived["choices"]
    rates, others, _ = add_rates_and_other(meta, data)
    active = meta.active.to_numpy()
    rows = meta.loc[active].reset_index(drop=True)
    seen = arr["hist"][active]
    y_named = arr["outcome"][active]
    keys = ["game", "team", "cut"]
    query = (
        rows[keys + ["block"]]
        .drop_duplicates()
        .sort_values(keys)
        .reset_index(drop=True)
    )
    group = rows.groupby(keys, sort=True).ngroup().to_numpy()
    ordered = list(query[keys].itertuples(index=False, name=None))
    assert all(
        k == ordered[i]
        for k, i in zip(rows[keys].itertuples(index=False, name=None), group)
    )
    outside = [others[key] for key in ordered]
    other_mass = np.array([v[0] for v in outside])
    other_z = np.stack([v[1] for v in outside])
    other_y = np.stack([v[2] for v in outside])
    total = np.array([v[3] for v in outside])
    counts, minutes, role_rate, exposure = np.array(
        [
            rates[key]
            for key in rows[keys + ["player"]].itertuples(index=False, name=None)
        ]
    ).T
    pre_s, live_s = cfg["actor_history_prior_minutes"], cfg["actor_live_prior_minutes"]
    pre_rate = (counts + pre_s * role_rate) / (minutes + pre_s)
    live_rate = (seen.sum(1) + live_s * pre_rate) / (exposure + live_s)
    active_mass = (
        (1 - other_mass[group])
        * live_rate
        / np.bincount(group, weights=live_rate)[group]
    )
    actor = np.r_[active_mass, other_mass]
    y = np.vstack([y_named, other_y])
    all_group = np.r_[group, np.arange(len(query))]
    np.testing.assert_array_equal(total, np.bincount(all_group, weights=y.sum(1)))
    held = query.block.eq("score").to_numpy()
    games, gi = np.unique(query.game[held], return_inverse=True)
    query_ids = np.flatnonzero(held)
    ranges = [np.flatnonzero(all_group == q) for q in query_ids]
    named_ranges = [ix[ix < len(rows)] for ix in ranges]
    assert len(games) == 67 and len(ranges) == 268
    match_index = np.repeat(gi, [len(ix) for ix in ranges])
    idx = np.concatenate(ranges)
    held_y = y[idx]
    y3 = held_y.reshape(-1, 3, 3)
    denom = np.bincount(match_index, weights=held_y.sum(1))
    att_denom = np.bincount(match_index, weights=y3[:, 2].sum(1))
    denoms = np.stack([denom] * (len(METRICS) - 1) + [att_denom], axis=1)
    boot = np.random.default_rng(19122026).multinomial(
        len(games), np.full(len(games), 1 / len(games)), size=5000
    )
    results, contributions = {}, {}
    for method, z in zone_maps.items():
        assert z.shape == seen.shape and np.isfinite(z).all() and (z > 0).all()
        cond_z = np.vstack([z, other_z])
        joint = actor[:, None] * cond_z
        np.testing.assert_allclose(cond_z.sum(1), 1.0, atol=1e-12)
        np.testing.assert_allclose(
            np.bincount(all_group, weights=joint.sum(1)), 1.0, atol=1e-12
        )
        z3 = cond_z[idx].reshape(-1, 3, 3)
        per_row = [
            -(held_y * np.log(joint[idx])).sum(1),
            -(held_y * np.log(cond_z[idx])).sum(1),
            -(y3.sum(1) * np.log(z3.sum(1))).sum(1),
            -(y3.sum(2) * np.log(z3.sum(2))).sum(1),
        ]
        per_game = [np.bincount(match_index, weights=v) for v in per_row]
        top = [top5_credit(joint[ix]) @ y[ix].ravel() for ix in ranges]
        att = [top5_credit(joint[ix, 6:]) @ y[ix, 6:].ravel() for ix in named_ranges]
        per_game.extend([np.bincount(gi, weights=top), np.bincount(gi, weights=att)])
        contributions[method] = np.stack(per_game, axis=1)
        results[method] = dict(
            zip(METRICS, (contributions[method].sum(0) / denoms.sum(0)).tolist())
        )
    pairs = {}
    for new, old in comparisons:
        gain = contributions[new] - contributions[old]
        gain[:, :4] *= -1
        ci = np.quantile((boot @ gain) / (boot @ denoms), [0.025, 0.975], axis=0)
        point = gain.sum(0) / denoms.sum(0)
        pairs[new + "_vs_" + old] = {
            m: dict(gain=float(pt), pair95=[float(lo), float(hi)])
            for m, pt, lo, hi in zip(METRICS, point, *ci)
        }
    sample = dict(
        calibration_games=111,
        evaluation_games=len(games),
        evaluation_team_windows=len(ranges),
        actions=int(denom.sum()),
        attacking_third_actions=int(att_denom.sum()),
        actions_other=int(other_y[held].sum()),
        attacking_third_actions_other=int(other_y[held, 6:].sum()),
    )
    return dict(sample=sample, scores=results, paired_improvements=pairs)


def run(data, reference_file, out):
    archived = json.loads(reference_file.read_text())
    cfg = archived["choices"]
    meta, arr, _ = panel(data)
    active = meta.active.to_numpy()
    rows = meta.loc[active].reset_index(drop=True)
    pre_s, live_s = cfg["actor_history_prior_minutes"], cfg["actor_live_prior_minutes"]
    prior_name, prior_k = cfg["z_prior"]
    prior = norm(arr[prior_name][active] + prior_k * arr["role"][active])
    seen = arr["hist"][active]
    y_named = arr["outcome"][active]
    cal = rows.block.eq("cal").to_numpy()
    assert rows.game[cal].nunique() == 111

    arms = {"flat_archived": cfg["z_self"]}
    flat_cal = [
        -(y_named[cal] * np.log(flat(prior[cal], seen[cal], k))).sum() for k in GRID
    ]
    arms["flat_tuned"] = GRID[np.argmin(flat_cal)]
    arm_z = {key: flat(prior, seen, k) for key, k in arms.items()}
    choice = {key: label(k) for key, k in arms.items()}
    maxdiff = {}
    for order in ("lane", "depth"):
        maxdiff[order] = max(
            float(
                np.abs(joint_z(prior, seen, k, k, order) - flat(prior, seen, k)).max()
            )
            for k in GRID
        )
        assert maxdiff[order] < 1e-12
        mk, ck = tune(prior[cal], seen[cal], y_named[cal], order)
        choice[order + "_first"] = dict(marginal=label(mk), within=label(ck))
        arm_z[order + "_first"] = joint_z(prior, seen, mk, ck, order)

    lane_k, depth_k = tune_two_marginal(prior[cal], seen[cal], y_named[cal])
    arm_z["two_marginal"] = two_marginal_z(prior, seen, lane_k, depth_k)
    choice["two_marginal"] = dict(lane=label(lane_k), depth=label(depth_k))
    # Multiplying each row and column by a positive scalar preserves every 2-by-2 odds ratio.
    odds_change = np.log(
        arm_z["two_marginal"].reshape(-1, 3, 3) / prior.reshape(-1, 3, 3)
    )
    np.testing.assert_allclose(
        np.diff(np.diff(odds_change, axis=1), axis=2), 0.0, atol=1e-12
    )
    comparisons = [
        ("flat_tuned", "flat_archived"),
        ("lane_first", "flat_tuned"),
        ("depth_first", "flat_tuned"),
        ("lane_first", "depth_first"),
        ("two_marginal", "flat_tuned"),
        ("lane_first", "two_marginal"),
    ]
    assessed = evaluate_zone_maps(meta, arr, data, archived, arm_z, comparisons)
    calibration = {
        key: float(-(y_named[cal] * np.log(z[cal])).sum() / y_named[cal].sum())
        for key, z in arm_z.items()
    }
    ref_method = "recent_actor_and_own_zone"
    for metric, original in [
        ("joint_nll", archived["scores"][ref_method]["joint_nll"]),
        ("top5_all", archived["scores"][ref_method]["top5_coverage"]),
        (
            "top5_attacking_third_named",
            archived["attacking_third_shortlist"]["coverage"][ref_method],
        ),
    ]:
        np.testing.assert_allclose(
            assessed["scores"]["flat_archived"][metric], original, rtol=0, atol=1e-12
        )
    report = dict(
        protocol="Exploratory reuse of 67 English training games previously scored; 88 warmup, 111 chronological calibration. First-half 15/30 min, past 15 minutes with 2 s embargo; future 15 min per qualifying team action. All known candidates and one pooled OTHER; no count or sequence forecast. Previous personal pregame profile, actor rates and OTHER fixed. Wyscout zone=3*attacking_depth_band+transverse_lane.",
        sample=assessed["sample"],
        metrics="NLL in nats per action. All-pitch top five can include OTHER; attacking-third top five ranks named players x zones 6-8, denominator includes OTHER. Both use fractional ties. Paired differences positive for an improvement; 5000 match-cluster percentile bootstrap, unadjusted intervals.",
        frozen=dict(
            pregame_zone_key=prior_name,
            pregame_zone_pseudocount=prior_k,
            actor_history_prior_minutes=pre_s,
            actor_live_prior_minutes=live_s,
        ),
        two_marginal_definition="Multiply the historical 3-by-3 table by independently shrunk lane and depth marginal-to-prior ratios and renormalize, preserving every pregame 2-by-2 odds ratio. Joint NLL searched on the same 21-by-21 grid.",
        search_grid=[label(k) for k in GRID],
        choices=choice,
        nested_check_max_absolute_probability_error=maxdiff,
        calibration_named_zone_conditional_nll=calibration,
        scores=assessed["scores"],
        paired_improvements=assessed["paired_improvements"],
    )
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.reference, args.out)

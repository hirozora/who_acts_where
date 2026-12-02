"""Transport two England-selected zone forecasts to the previously examined December 2017 French panel.

The 15/30-minute axis comparison and the 30-minute template comparison preserve their
respective English histories, priors, information cutoffs, and fitted hyperparameters.
"""

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_zones import (
    BOOT_SEED,
    CUTOFFS,
    SCORE,
    WARMUP,
    ZERO,
    by_player,
    manifest_games,
    permitted_prefix,
)
from template_modes import mixture_predictions, updated
from scipy.special import softmax
from teammate_histories import log_predictive
from gate_ablations import linear_design
from gate_lanes import frozen_gate_lanes, gate_features, gate_prediction
from window_joint import first_half_minutes, top5_credit
from window_axis_shrinkage import flat, joint_z, two_marginal_z
from within_match_windows import normalize


def own_lanes(
    keys,
    p,
    role_prior,
    seen,
    past,
    config,
    conditional9,
    variance_scale,
    roles,
    frozen_gates,
    fitted_controls,
):
    mean = p.reshape(-1, 3, 3).sum(1)
    observed = seen.reshape(-1, 3, 3).sum(1)
    strength, smooth, weight = config["strength"], config["shrink"], config["evidence_weight"]
    history = np.zeros((len(keys), 1 + max(len(past[k]) for k in keys), 3))
    for i, key in enumerate(keys):
        if past[key]:
            history[i, 1 : len(past[key]) + 1] = np.stack(past[key]).reshape(-1, 3, 3).sum(1)
    gated_lanes = {
        name: frozen_gate_lanes(p, seen, history, roles, frozen_gates, name)
        for name in ("player_gate", "lane_gate")
    }
    raw, names = gate_features(p, seen, history, roles)["lane_gate"]
    for name, parameters in fitted_controls.items():
        indexes = [names.index(field) for field in parameters["features"]]
        x = (raw[..., indexes] - np.array(parameters["centers"])) / np.array(parameters["scales"])
        x = np.concatenate([np.ones_like(x[..., :1]), x], axis=-1)
        w = np.array(parameters["weights_with_intercept"])
        if name == "linear_logit":
            offset, design = linear_design(x, mean, observed)
            gated_lanes[name] = softmax(offset + design @ w, axis=1)
        else:
            assert name == "no_match_dispersion"
            gated_lanes[name] = gate_prediction(w, x, mean, observed)[0]
    # The gate sees only actual historical encounters. The template itself
    # additionally reserves a pseudo-match representing the pre-match role.
    history[:, 0] = 20 * role_prior.reshape(-1, 3, 3).sum(1)
    totals = history.sum(-1)
    valid = totals > 0
    regularizer = smooth * valid
    regularizer[:, 0] = 0
    masses = totals + regularizer
    case = (history + regularizer[:, :, None] * mean[:, None]) / np.maximum(masses, 1.0)[:, :, None]
    case = np.where(valid[:, :, None], case, mean[:, None])
    np.testing.assert_allclose((case * masses[:, :, None]).sum(1) / masses.sum(1, keepdims=True), mean)
    relative = log_predictive(case, observed, strength) - log_predictive(mean[:, None], observed, strength)
    logits = np.full_like(masses, -np.inf)
    np.log(masses, out=logits, where=valid)
    selected = (softmax(logits + weight * relative, axis=1)[:, :, None] * case).sum(1)
    lane = (observed + strength * selected) / (observed.sum(1, keepdims=True) + strength)
    cond = conditional9.reshape(-1, 3, 3)
    depth_cond = cond / cond.sum(1, keepdims=True)
    mixture = (depth_cond * lane[:, None]).reshape(-1, 9)
    w = masses / masses.sum(1, keepdims=True)
    between = ((case - mean[:, None]) ** 2).sum(2)
    within = (1 - (case**2).sum(2)) / (strength + 1)
    trace = (w * (between + within)).sum(1)
    concentration = ((1 - (mean**2).sum(1)) / trace - 1)[:, None]
    assert (concentration > 0).all()
    out = {"own_lane_matches": mixture}
    for model, prob in gated_lanes.items():
        out[model] = (depth_cond * prob[:, None]).reshape(-1, 9)
    for name, scale in (("matched_variance", 1.0), ("calibrated_variance", variance_scale)):
        eff = scale * concentration
        adjusted = (observed + eff * mean) / (observed.sum(1, keepdims=True) + eff)
        out[name] = (depth_cond * adjusted[:, None]).reshape(-1, 9)
    return out


def shortlist(keys, forecast, named_outcomes, all_outcomes, lineups, sec, seen, rates, config):
    # Choose five named player-zones per team (including players with zero future
    # events). The evaluation denominator includes future substitute actions.
    lookup = {(v.team_id, v.player_id): v for v in lineups.itertuples()}
    current = sec / 60
    raw = []
    for i, key in enumerate(keys):
        club, player = key
        v = lookup[key]
        r0 = rates["role", v.role]
        tr = rates["club_role", (club, v.role)]
        pr = rates["person", key]
        league = (r0[0] + 1) / (r0[1] + 2)
        team = (tr[0] + 180 * league) / (tr[1] + 180)
        prematch = (pr[0] + config["actor_history_prior_minutes"] * team) / (
            pr[1] + config["actor_history_prior_minutes"]
        )
        exposure = first_half_minutes(v, current - 15, current - 2 / 60)
        live = (seen[i].sum() + config["actor_live_prior_minutes"] * prematch) / (
            exposure + config["actor_live_prior_minutes"]
        )
        raw.append(live)
    raw = np.array(raw)
    club_ids = np.array([k[0] for k in keys])
    metrics = {}
    for name, cells in (("all_zones", slice(0, 9)), ("attacking_third", slice(6, 9))):
        n = sum(yy[cells].sum() for yy in all_outcomes.values())
        hits = {
            model: 0.0
            for model in (
                "flat_9",
                "lane_first",
                "two_marginal",
                "own_lane_matches",
                "calibrated_variance",
                "player_gate",
                "lane_gate",
                "linear_logit",
                "no_match_dispersion",
            )
        }
        for club in np.unique(club_ids):
            ix = club_ids == club
            for model in hits:
                prob = raw[ix, None] * forecast[model][ix, cells]
                hits[model] += top5_credit(prob) @ named_outcomes[ix, cells].ravel()
        metrics[name] = (n, hits)
    return metrics


def conditional_forecasts(
    events, lineups, global_role, team_role, personal, earlier_matches, axis_matches, rates, config
):
    t = events.event_sec
    roster_roles = {(v.team_id, v.player_id): v.role for v in lineups.itertuples()}
    assert len(roster_roles) == len(lineups)
    axis_totals, template_totals, top5 = [], [], []
    for sec in CUTOFFS:
        known = lineups[
            (lineups.start <= sec / 60)
            & (lineups.sub_end > sec / 60)
            & ~((lineups.card_period == 0) & (lineups.card_sec <= sec))
        ]
        active = set(zip(known.team_id, known.player_id))
        recent = by_player(events[(t >= sec - 900) & (t < sec - 2)])
        future = by_player(events[(t >= sec) & (t < sec + 900)])
        keys = sorted(active)

        def club_prior(key, scheme):
            team, r = key[0], roster_roles[key]
            gp = normalize(global_role[scheme, r] + 1.0)
            return normalize(team_role[scheme, team, r] + 60.0 * gp)

        p = np.stack([normalize(personal["axis", k] + 20 * club_prior(k, "axis")) for k in keys])
        seen = np.stack([recent.get(k, ZERO) for k in keys])
        y = np.stack([future.get(k, ZERO) for k in keys])
        axis = config["axis"]
        flat_pred = flat(p, seen, axis["flat_9"])
        predictions = {"pregame": p, "flat_9": flat_pred}
        for label, axis_order in (("lane_first", "lane"), ("depth_first", "depth")):
            first, second = axis[label]
            predictions[label] = joint_z(p, seen, first, second, axis_order)
        predictions["two_marginal"] = two_marginal_z(p, seen, *axis["two_marginal"])
        role_prior = np.stack([club_prior(k, "axis") for k in keys])
        predictions.update(
            own_lanes(
                keys,
                p,
                role_prior,
                seen,
                axis_matches,
                config["own_match"],
                predictions["lane_first"],
                config["variance_scale"],
                np.array([roster_roles[k] for k in keys]),
                config["frozen_gates"],
                config["frozen_controls"],
            )
        )
        top5.append(shortlist(keys, predictions, y, future, lineups, sec, seen, rates, config))
        count = sum(v.sum() for v in future.values())
        axis_totals.append((count, y.sum(), loss_per_model(predictions, y)))
        if sec == 900:
            continue
        early = by_player(events[(t >= 0) & (t < 898)])
        keys = sorted(active | ((set(early) | set(recent)) & set(roster_roles)))
        team = np.array([key[0] for key in keys])
        p = np.stack([normalize(personal["template", k] + 20 * club_prior(k, "template")) for k in keys])
        x = np.stack([recent.get(k, ZERO) for k in keys])
        prefix = x + np.stack([early.get(k, ZERO) for k in keys])
        y = np.stack([future.get(k, ZERO) if k in active else ZERO for k in keys])
        template = config["template"]
        base = p.copy()
        for club in np.unique(team):
            ix = team == club
            obs = x[ix].sum(0) - x[ix]
            peers = x[ix].sum(1, keepdims=True) * p[ix]
            peers = peers.sum(0) - peers
            eligible = obs.sum(1) > 0
            ratio = np.ones(obs.shape, dtype=float)
            ref = normalize(peers[eligible])
            ratio[eligible] = normalize(obs[eligible] + 25.0 * ref) / ref
            base[ix] = normalize(p[ix] * ratio ** template["teammate_exponent"])
        lengths = np.array([len(earlier_matches[k]) for k in keys])
        prior_games = np.zeros((len(keys), lengths.max() + 1, 9))
        for row, key in enumerate(keys):
            if lengths[row]:
                prior_games[row, 1 : lengths[row] + 1] = earlier_matches[key]
        valid = np.arange(prior_games.shape[1])[None, :] <= lengths[:, None]
        np.testing.assert_array_equal(
            prior_games.sum(1), np.stack([personal["template", key] for key in keys])
        )
        lane, depth = template["axis_strengths"]
        predictions = {"common_prior": base, "single_axis": updated(base, prefix, lane, depth)}
        for mode in ("select_only", "select_and_update"):
            strength, tau = template[mode]
            forecasts = mixture_predictions(prior_games, valid, base, prefix, strength, [0, tau], lane, depth)
            predictions[mode] = forecasts[mode, tau]
            if mode == "select_and_update":
                predictions["fixed_weights_and_update"] = forecasts[mode, 0]
        template_totals.append((count, y.sum(), loss_per_model(predictions, y)))
    return axis_totals, template_totals, top5


def loss_per_model(predictions, labels):
    out = {}
    for name, pred in predictions.items():
        np.testing.assert_allclose(pred.sum(1), 1.0, atol=1e-12)
        assert (pred > 0).all()
        out[name] = float(-(labels * np.log(pred)).sum())
    return out


def summarize(matches, boot, comparisons):
    all_counts = np.array([sum(r[0] for r in rows) for rows in matches])
    named = np.array([sum(r[1] for r in rows) for rows in matches])
    sums = {key: np.array([sum(r[2][key] for r in rows) for rows in matches]) for key in matches[0][0][2]}
    results = {}
    for new, old in comparisons:
        delta = sums[old] - sums[new]
        gains = (boot @ delta) / (boot @ named)
        results[f"{new}_over_{old}"] = {
            "nats_per_named_action": float(delta.sum() / named.sum()),
            "paired_match_95": np.quantile(gains, [0.025, 0.975]).tolist(),
        }
    return {
        "all_actions": int(all_counts.sum()),
        "named_actions": int(named.sum()),
        "nll": {k: float(v.sum() / named.sum()) for k, v in sums.items()},
        "comparisons": results,
    }


def run(a):
    # Load each English model's pre-selected settings without using French outcomes.
    axis_spec = json.loads(a.english_axis.read_text())
    axis_cfg = axis_spec["choices"]
    lanes_cfg = json.loads(a.english_lanes.read_text())["fitted_on_middle_111"]
    template_cfg = json.loads(a.english_template.read_text())["training"]
    modes = template_cfg["templates"]
    config = {
        "axis": {
            "flat_9": axis_cfg["flat_tuned"],
            "two_marginal": [axis_cfg["two_marginal"]["lane"], axis_cfg["two_marginal"]["depth"]],
            **{k: [axis_cfg[k]["marginal"], axis_cfg[k]["within"]] for k in ("lane_first", "depth_first")},
        },
        "own_match": lanes_cfg["own_match"],
        "variance_scale": lanes_cfg["variance_scale"],
        "frozen_gates": json.loads(a.english_gate.read_text())["calibration"]["trainable"],
        "frozen_controls": {
            name: params
            for name, params in json.loads(a.english_controls.read_text())["fitted"].items()
            if name in ("linear_logit", "no_match_dispersion")
        },
        **{k: axis_spec["frozen"][k] for k in ("actor_history_prior_minutes", "actor_live_prior_minutes")},
        "template": {
            "teammate_exponent": template_cfg["common_prior_team_exponent"],
            "axis_strengths": [template_cfg["common_lane_shrinkage"], template_cfg["common_depth_shrinkage"]],
            **{k: [p["previous_match_shrinkage"], p["prefix_likelihood_power"]] for k, p in modes.items()},
        },
    }
    assert template_cfg["common_prior_player_shrinkage"] == 20
    games = manifest_games(a.manifest)
    ids = {game for _, game in games}
    table = permitted_prefix(
        a.actions, ids, ["team_id", "player_id", "period", "event_sec", "zone", "actor_role"]
    )
    table = table[(table.period == "1H") & (table.event_sec < 2700)]
    assert (table.event_sec >= 0).all() and table.zone.between(0, 8).all()
    events = dict(tuple(table.groupby("match_id")))
    table = permitted_prefix(
        a.roster, ids, ["team_id", "player_id", "start", "sub_end", "card_period", "card_sec", "role"]
    )
    rosters = dict(tuple(table.groupby("match_id")))
    global_role, team_role, personal = [defaultdict(lambda: np.zeros(9)) for _ in range(3)]
    earlier_matches = defaultdict(list)
    axis_matches = defaultdict(list)
    rates = defaultdict(lambda: np.zeros(2))
    axis_scores, template_scores, ranking_scores = [], [], []
    for date, group in itertools.groupby(games, key=lambda item: item[0]):
        today = [m for _, m in group]
        if date >= SCORE:
            for m in today:
                az, tp, hit = conditional_forecasts(
                    events[m],
                    rosters[m],
                    global_role,
                    team_role,
                    personal,
                    earlier_matches,
                    axis_matches,
                    rates,
                    config,
                )
                ranking_scores.append(hit)
                axis_scores.append(az)
                template_scores.append(tp)
        for m in today:
            roles = {(v.team_id, v.player_id): v.role for v in rosters[m].itertuples()}
            for (t, p, act_role), g in events[m].groupby(["team_id", "player_id", "actor_role"]):
                count = np.bincount(g.zone, minlength=9)
                global_role["axis", act_role] += count
                team_role["axis", t, act_role] += count
                personal["axis", (t, p)] += count
            complete_counts = by_player(events[m])
            for v in rosters[m].itertuples():
                minutes = first_half_minutes(v)
                if minutes > 0:
                    key = v.team_id, v.player_id
                    stats = np.array([complete_counts.get(key, ZERO).sum(), minutes])
                    rates["role", v.role] += stats
                    rates["club_role", (v.team_id, v.role)] += stats
                    rates["person", key] += stats
            for key, count in complete_counts.items():
                axis_matches[key].append(count)
                if key in roles:
                    role = roles[key]
                    global_role["template", role] += count
                    team_role["template", key[0], role] += count
                    personal["template", key] += count
                    earlier_matches[key].append(count)
    n = len(axis_scores)
    boot = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), 10000)
    comp_axis = [
        ("flat_9", "pregame"),
        ("lane_first", "flat_9"),
        ("depth_first", "flat_9"),
        ("lane_first", "depth_first"),
        ("own_lane_matches", "lane_first"),
        ("two_marginal", "lane_first"),
        ("own_lane_matches", "two_marginal"),
        ("own_lane_matches", "matched_variance"),
        ("own_lane_matches", "calibrated_variance"),
        ("calibrated_variance", "lane_first"),
        ("lane_gate", "own_lane_matches"),
        ("lane_gate", "linear_logit"),
        ("lane_gate", "no_match_dispersion"),
        ("lane_gate", "two_marginal"),
        ("lane_gate", "player_gate"),
        ("lane_gate", "calibrated_variance"),
        ("player_gate", "own_lane_matches"),
    ]
    comp_template = [
        ("select_only", "common_prior"),
        ("select_only", "single_axis"),
        ("select_and_update", "single_axis"),
        ("select_and_update", "fixed_weights_and_update"),
    ]
    out = {
        "design": "Reuses the 40 French December 2017 games examined in transfer_france.json. No French tuning. Conditional on future action having a named actor in the cutoff roster. Clusters are games, pointwise paired percentile intervals, 10,000 draws.",
        "inputs": {
            k: str(getattr(a, k))
            for k in (
                "actions",
                "roster",
                "manifest",
                "english_axis",
                "english_template",
                "english_lanes",
                "english_gate",
                "english_controls",
            )
        },
        "follow_up": "The fixed English two-marginal, variance-matched and English supervised gates and their mechanism controls were added after first seeing these French games and the initial French method scores. No French coefficient was estimated.",
        "prior_start": WARMUP,
        "scoring_start": SCORE,
        "cutoff_inclusive": "2017-12-31",
        "warmup_matches": len(games) - n,
        "scoring_matches": n,
        "bootstrap_seed": BOOT_SEED,
        "fixed_english_settings": config,
        "axis_15_and_30": summarize(axis_scores, boot, comp_axis),
        "axis_by_minute": {
            str(m // 60): summarize([[r[j]] for r in axis_scores], boot, comp_axis)
            for j, m in enumerate(CUTOFFS)
        },
        "template_at_minute_30": summarize(template_scores, boot, comp_template),
    }
    out["top5_named"] = {}
    for target in ("all_zones", "attacking_third"):
        rows = [[r[target] for r in pair] for pair in ranking_scores]
        n_per_game = np.array([sum(r[0] for r in match) for match in rows])
        nhits = {k: np.array([sum(r[1][k] for r in match) for match in rows]) for k in rows[0][0][1]}
        delta = nhits["own_lane_matches"] - nhits["lane_first"]
        delta_two = nhits["own_lane_matches"] - nhits["two_marginal"]
        delta_var = nhits["own_lane_matches"] - nhits["calibrated_variance"]
        out["top5_named"][target] = {
            "future_actions_including_outside_roster": int(n_per_game.sum()),
            "coverage_fraction": {k: float(v.sum() / n_per_game.sum()) for k, v in nhits.items()},
            "own_lane_matches_over_lane_first_fraction": float(delta.sum() / n_per_game.sum()),
            "paired_match_95": np.quantile((boot @ delta) / (boot @ n_per_game), [0.025, 0.975]).tolist(),
            "own_lane_matches_over_two_marginal_fraction": float(delta_two.sum() / n_per_game.sum()),
            "over_two_marginal_paired_match_95": np.quantile(
                (boot @ delta_two) / (boot @ n_per_game), [0.025, 0.975]
            ).tolist(),
            "own_lane_matches_over_calibrated_variance_fraction": float(delta_var.sum() / n_per_game.sum()),
            "over_calibrated_variance_paired_match_95": np.quantile(
                (boot @ delta_var) / (boot @ n_per_game), [0.025, 0.975]
            ).tolist(),
        }
        for baseline in (
            "own_lane_matches",
            "two_marginal",
            "calibrated_variance",
            "player_gate",
            "linear_logit",
            "no_match_dispersion",
        ):
            diff = nhits["lane_gate"] - nhits[baseline]
            out["top5_named"][target]["lane_gate_over_" + baseline] = {
                "absolute_coverage_gain": float(diff.sum() / n_per_game.sum()),
                "paired_match_95": np.quantile((boot @ diff) / (boot @ n_per_game), [0.025, 0.975]).tolist(),
            }
    a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "actions",
        "roster",
        "manifest",
        "english-axis",
        "english-template",
        "english-lanes",
        "english-gate",
        "english-controls",
        "out",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())

"""Fixed prospective December 2017 check of England-selected person/zone laws in Germany."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from france_methods import own_lanes
from transfer_zones import (
    BOOT_SEED,
    CUTOFFS,
    WARMUP,
    SCORE,
    STOP,
    ZERO,
    by_player,
    permitted_prefix,
)
from window_axis_shrinkage import joint_z, two_marginal_z
from window_joint import first_half_minutes, top5_credit
from window_roles import active_at, norm

MODELS = ("lane_gate", "own_lane_matches", "two_marginal")
METRICS = (
    "zone_nll_given_named_person",
    "joint_nll_including_other",
    "named_top5_attacking_third",
)


def germany_games(path):
    assert path.name == "Germany_model_train.json"
    manifest = json.loads(path.read_text())
    assert all(
        v["league"] == "Germany" and v["split"] == "model_train" for v in manifest
    )
    result = []
    for v in manifest:
        day = datetime.fromtimestamp(v["kickoff"], timezone.utc).date().isoformat()
        if WARMUP <= day < STOP:
            result.append((day, v["match_id"]))
    assert len(result) == len({match for _, match in result}) and result
    return sorted(result)


def actor_rates(known, sec, seen, rates, pre_k, live_k):
    out = []
    for v, history in zip(known.itertuples(), seen):
        club, person = v.team_id, v.player_id
        r, t, p = (
            rates["role", v.role],
            rates["team_role", club, v.role],
            rates["player", club, person],
        )
        league = (r[0] + 1) / (r[1] + 2)
        team = (t[0] + 180 * league) / (t[1] + 180)
        pre = (p[0] + pre_k * team) / (p[1] + pre_k)
        exposure = first_half_minutes(v, sec / 60 - 15, sec / 60 - 2 / 60)
        out.append((history.sum() + live_k * pre) / (exposure + live_k))
    return np.asarray(out)


def held_forecasts(keys, known, seen, history, role_all, role_club, spec):
    roles = known.role.to_numpy()
    role_p = np.stack(
        [
            norm(role_club[k[0], r] + 60 * norm(role_all[r] + 1))
            for k, r in zip(keys, roles)
        ]
    )
    past_counts = np.stack(
        [np.sum(history[k], axis=0) if history[k] else ZERO for k in keys]
    )
    pre = norm(past_counts + spec["prior_k"] * role_p)
    first, second = spec["hierarchical"]
    base = joint_z(pre, seen, first, second, "lane")

    def forecasts(gates, controls):
        return own_lanes(
            keys,
            pre,
            role_p,
            seen,
            history,
            spec["own"],
            base,
            spec["variance"],
            roles,
            gates,
            controls,
        )

    proposed = forecasts(spec["eng_gates"], spec["controls"])
    result = {k: proposed[k] for k in (*MODELS[:2], *spec["controls"])}
    result["two_marginal"] = two_marginal_z(pre, seen, *spec["two_marginal"])
    if spec["calendar"]:
        calendar = spec["calendar"]
        limited = forecasts(
            {**spec["eng_gates"], "lane_gate": calendar["lane_gate"]},
            {"linear_logit": calendar["linear_logit"]},
        )
        for name in calendar:
            result["calendar_" + name] = limited[name]
    if spec["mlp_fits"]:
        from nonlinear_control import frozen_nonlinear

        prior_games = np.zeros((len(keys), 1 + max(len(history[k]) for k in keys), 3))
        for i, key in enumerate(keys):
            if history[key]:
                prior_games[i, 1 : len(history[key]) + 1] = (
                    np.stack(history[key]).reshape(-1, 3, 3).sum(1)
                )
        depth = (seen + second * pre).reshape(-1, 3, 3)
        depth /= depth.sum(1, keepdims=True)
        for name, settings in spec["mlp_fits"].items():
            lane = frozen_nonlinear(pre, seen, prior_games, roles, settings)
            result[name] = (depth * lane[:, None]).reshape(-1, 9)
    return result


def outside_forecast(all_other, club_other):
    mass = (all_other[:9].sum() + 1) / (all_other[9] + 2)
    local_mass = (club_other[:9].sum() + 500 * mass) / (club_other[9] + 500)
    z = norm(club_other[:9] + 30 * norm(all_other[:9] + 1))
    return local_mass, z


def exposures(roster, events, rates, role_all, role_club, history):
    complete = by_player(events)
    for key, c in complete.items():
        history[key].append(c)
    for (team, r), g in events.groupby(["team_id", "actor_role"], sort=False):
        c = np.bincount(g.zone, minlength=9)
        role_all[r] += c
        role_club[team, r] += c
    for v in roster.itertuples():
        m = first_half_minutes(v)
        if m > 0:
            a = np.array([complete.get((v.team_id, v.player_id), ZERO).sum(), m])
            rates["role", v.role] += a
            rates["team_role", v.team_id, v.role] += a
            rates["player", v.team_id, v.player_id] += a


def evaluate_fixture_windows(args, fixtures, mlp_fits=None):
    """Score the permitted fixtures using common English recipes and earlier local matches."""
    ids = {m for _, m in fixtures}
    # The French reader uses the match-ID column alone to establish and assert
    # a contiguous prefix before materialising any action or roster attributes.
    e = permitted_prefix(
        args.data / "actions.parquet",
        ids,
        ["team_id", "player_id", "period", "event_sec", "zone", "actor_role"],
    )
    roster = permitted_prefix(
        args.data / "onpitch.parquet",
        ids,
        ["team_id", "player_id", "start", "sub_end", "card_period", "card_sec", "role"],
    )
    e = e[(e.period == "1H") & (e.event_sec < 2700)]
    assert (e.event_sec >= 0).all() and e.zone.between(0, 8).all()
    events = dict(tuple(e.groupby("match_id")))
    rosters = dict(tuple(roster.groupby("match_id")))
    axis = json.loads(args.english_axis.read_text())
    settings = json.loads(args.english_lanes.read_text())["fitted_on_middle_111"]
    gates = json.loads(args.english_gate.read_text())["calibration"]["trainable"]
    control_names = ("linear_logit", "no_match_dispersion")
    if args.english_controls:
        fitted = json.loads(args.english_controls.read_text())["fitted"]
        controls = {name: fitted[name] for name in control_names}
        assert (
            len(controls["linear_logit"]["weights_with_intercept"])
            == len(gates["lane_gate"]["weights_with_intercept"])
            == 19
        )
    else:
        controls = {}
    calendar = {}
    if args.english_calendar:
        calendar_fit = json.loads(args.english_calendar.read_text())
        calendar = dict(
            lane_gate=calendar_fit["calibration"]["trainable"]["lane_gate"],
            linear_logit=calendar_fit["fitted"]["linear_logit"],
        )
        assert all(len(v["weights_with_intercept"]) == 19 for v in calendar.values())
    mlp_fits = {} if mlp_fits is None else mlp_fits
    models = (*MODELS, *controls, *("calendar_" + k for k in calendar), *mlp_fits)
    config = axis["choices"]
    frozen = axis["frozen"]
    spec = dict(
        own=settings["own_match"],
        mlp_fits=mlp_fits,
        eng_gates=gates,
        controls=controls,
        calendar=calendar,
        variance=settings["variance_scale"],
        hierarchical=(config["lane_first"]["marginal"], config["lane_first"]["within"]),
        two_marginal=(config["two_marginal"]["lane"], config["two_marginal"]["depth"]),
        prior_k=frozen["pregame_zone_pseudocount"],
    )
    assert spec["hierarchical"] == (10, 64) and spec["two_marginal"] == (10, 36)
    assert (
        spec["own"] == {"shrink": 5, "strength": 20, "evidence_weight": 0.5}
        and spec["prior_k"] == 20
    )
    assert frozen["pregame_zone_key"] == "entire" and (
        frozen["actor_history_prior_minutes"],
        frozen["actor_live_prior_minutes"],
    ) == (90, 80)
    rates = defaultdict(lambda: np.zeros(2))
    role_all, role_club = [defaultdict(lambda: np.zeros(9)) for _ in range(2)]
    history = defaultdict(list)
    other = defaultdict(lambda: np.zeros(10))
    output = []
    for day, group in itertools.groupby(fixtures, key=lambda v: v[0]):
        matches = [m for _, m in group]
        updates = []
        for match in matches:
            ev, roster = events[match], rosters[match]
            count = np.zeros(7, dtype=int)
            scores = {name: np.zeros(3) for name in models}
            for sec in CUTOFFS:
                known = active_at(roster, sec / 60).sort_values(
                    ["team_id", "player_id"]
                )
                assert not known.duplicated(["team_id", "player_id"]).any()
                clubs = known.team_id.to_numpy()
                keys = list(zip(clubs, known.player_id))
                assert len(np.unique(clubs)) == 2
                t = ev.event_sec
                future = by_player(ev[(t >= sec) & (t < sec + 900)])
                assert all(k[0] in clubs for k in future)
                if day >= SCORE:
                    recent = by_player(ev[(t >= sec - 900) & (t < sec - 2)])
                    seen = np.stack([recent.get(k, ZERO) for k in keys])
                    named_y = np.stack([future.get(k, ZERO) for k in keys])
                    raw_rates = actor_rates(
                        known,
                        sec,
                        seen,
                        rates,
                        frozen["actor_history_prior_minutes"],
                        frozen["actor_live_prior_minutes"],
                    )
                    predictions = held_forecasts(
                        keys, known, seen, history, role_all, role_club, spec
                    )
                for club in np.unique(clubs):
                    ix = clubs == club
                    missing = np.zeros(9)
                    total = 0
                    for key, obs in future.items():
                        if key[0] != club:
                            continue
                        total += int(obs.sum())
                        if key not in keys:
                            missing += obs
                    updates.append((club, sec, np.r_[missing, total]))
                    if day < SCORE:
                        continue
                    y = named_y[ix]
                    all_y = np.vstack([y, missing])
                    assert all_y.sum() == total
                    count += np.array(
                        [
                            1,
                            len(y),
                            sum(y.sum(1) == 0),
                            y.sum(),
                            total,
                            all_y[:, 6:].sum(),
                            missing[6:].sum(),
                        ],
                        dtype=int,
                    )
                    other_prob, other_z = outside_forecast(
                        other["all", sec], other[club, sec]
                    )
                    act = (1 - other_prob) * norm(raw_rates[ix])
                    for name, z in predictions.items():
                        prob = z[ix]
                        np.testing.assert_allclose(prob.sum(1), 1.0, rtol=0, atol=1e-12)
                        joint = np.vstack([act[:, None] * prob, other_prob * other_z])
                        assert joint.min() > 0
                        np.testing.assert_allclose(joint.sum(), 1.0, rtol=0, atol=1e-12)
                        scores[name] += np.array(
                            [
                                -(y * np.log(prob)).sum(),
                                -(all_y * np.log(joint)).sum(),
                                top5_credit(joint[:-1, 6:]) @ y[:, 6:].ravel(),
                            ]
                        )
            if day >= SCORE:
                output.append((day, match, count, scores))
        # A game contributes to priors only after all forecasts on its date.
        for match in matches:
            exposures(
                rosters[match], events[match], rates, role_all, role_club, history
            )
        for club, sec, vec in updates:
            other["all", sec] += vec
            other[club, sec] += vec
    cluster_counts = np.stack([v[2] for v in output])
    cols = (
        "team_windows",
        "named_candidate_windows",
        "named_candidate_windows_zero_target",
        "named_actions",
        "all_actions",
        "attacking_third_actions",
        "attacking_third_other_actions",
    )
    denominator = cluster_counts[:, 3:6]
    n = len(output)
    boot = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), 10000)
    den = denominator.sum(0)
    game_scores = {name: np.stack([r[3][name] for r in output]) for name in models}
    scores = {
        name: dict(zip(METRICS, (v.sum(0) / den).tolist()))
        for name, v in game_scores.items()
    }
    contrasts = {}
    pairs = [("lane_gate", baseline) for baseline in (*MODELS[1:], *controls)]
    if calendar:
        pairs.append(("calendar_lane_gate", "calendar_linear_logit"))
    if mlp_fits:
        pairs += [("lane_gate", "mlp"), ("calendar_lane_gate", "calendar_mlp")]
    for candidate, baseline in pairs:
        delta = (game_scores[candidate] - game_scores[baseline]) * np.array([-1, -1, 1])
        ci = np.quantile((boot @ delta) / (boot @ denominator), [0.025, 0.975], axis=0)
        contrasts[candidate + "_over_" + baseline] = {
            k: dict(gain=float(pt), paired_match_95=[float(lo), float(hi)])
            for k, pt, lo, hi in zip(METRICS, delta.sum(0) / den, *ci)
        }
    total = dict(zip(cols, cluster_counts.sum(0).tolist()))
    total["other_actions"] = total["all_actions"] - total["named_actions"]
    total["named_action_coverage"] = total["named_actions"] / total["all_actions"]
    result = dict(
        metrics="Conditional NLL per named action, joint NLL per observed team action including nine OTHER cells, and top five named player x attacking-third cells per team with credit divided by all attacking-third actions including OTHER. Positive contrasts favor lane_gate. Match-cluster percentile 95% pointwise bootstrap, 10000 draws.",
        inputs={
            k: str(v) for k, v in vars(args).items() if k != "out" and v is not None
        },
        fixed=dict(
            template=spec["own"],
            depth_conditional=64,
            two_marginal=spec["two_marginal"],
            gate=gates["lane_gate"],
            actor_pregame_minutes=90,
            actor_live_minutes=80,
        ),
        warmup_games=len(fixtures) - n,
        scoring_games=n,
        first_scored_date=output[0][0],
        last_scored_date=output[-1][0],
        bootstrap_seed=BOOT_SEED,
        counts=total,
        scores=scores,
        contrasts=contrasts,
        match_totals=[
            dict(
                day=d,
                match_id=m,
                denominators=dict(zip(METRICS, c[3:6].tolist())),
                numerators={k: dict(zip(METRICS, v.tolist())) for k, v in s.items()},
            )
            for d, m, c, s in output
        ],
    )
    if controls:
        result["fixed"]["posthoc_controls"] = controls
    if calendar:
        result["calendar_sensitivity"] = (
            "Post-hoc. Only the two 19-coefficient lane update functions, their scalers and regularization were fitted on the shorter pre-December English prefix. Other preselected hyperparameters are shared and retained. The shared within-lane depth term cancels exactly in the paired NLL comparison."
        )
        result["fixed"]["calendar_coefficients"] = calendar
    return result


def run(args):
    result = evaluate_fixture_windows(args, germany_games(args.manifest))
    result["design"] = (
        "Post-hoc mechanism checks on the same December 2017 German 36 games. Added after evaluating the pre-specified controls in germany_methods.json. English fits, input windows, actor probabilities, OTHER and scoring rules are identical. The linear logit model has the same 19 free coefficients as the lane gate. The no-dispersion model drops separate past-match profile features and retains the aggregated history."
        if args.english_controls
        else "Protocol specified before first German scores in germany_check_plan.md. Germany_model_train IDs dated 2017-08-01 through 2017-12-31 only. December scoring; rolling completed prior days contribute local histories. Two first-half team windows, next 15 minutes; previous 15 minutes omit the last 2 seconds. England coefficients, scalers, actor and OTHER equations frozen. Target is the distribution per team action; no event-count forecast."
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "manifest",
        "english-axis",
        "english-lanes",
        "english-gate",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--english-controls",
        type=Path,
        help="Include separately reported post-hoc English-fitted mechanism controls.",
    )
    parser.add_argument(
        "--english-calendar",
        type=Path,
        help="English gate and linear control fits truncated at the end of November.",
    )
    run(parser.parse_args())

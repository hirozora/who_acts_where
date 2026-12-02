"""Forecast the participant and 3x3 origin of a team's open-play actions over its next 15 minutes.
Only the standalone England_train extract (266 games) is read, with splits by match day.
"""

import argparse
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from window_roles import (
    FIELDS,
    ROSTER,
    ZERO,
    counts_map,
    norm,
    panel,
    vector_group_sum,
    active_at,
    fit_zone_models,
)


def first_half_minutes(row, start=0.0, end=45.0):
    left = max(start, row.start)
    red = row.card_sec / 60 if row.card_period == 0 else np.inf
    return max(0.0, min(end, row.sub_end, red) - left)


def add_rates_and_other(meta, data):
    a = pd.read_parquet(data / "actions.parquet", columns=FIELDS)
    r = pd.read_parquet(data / "onpitch.parquet", columns=ROSTER)
    rr = {i: z for i, z in r.groupby("match_id")}
    ah = {i: z for i, z in a[a.period == "1H"].groupby("match_id")}
    gs = (
        a[["match_id", "kickoff"]]
        .drop_duplicates()
        .sort_values(["kickoff", "match_id"])
        .reset_index(drop=True)
    )
    gs["order"] = np.arange(len(gs))
    gs["day"] = pd.to_datetime(gs.kickoff, unit="s", utc=True).dt.date
    assert len(gs) == 266 and all(gs.day[i - 1] < gs.day[i] for i in (88, 199))
    personal, role, clubrole = [defaultdict(lambda: np.zeros(2)) for _ in range(3)]
    outsider = defaultdict(lambda: np.zeros(10))
    global_outsider = defaultdict(lambda: np.zeros(10))
    metarates = {}
    others = {}
    cnt_zero_exposure = 0.0
    for _, day in gs.groupby("day", sort=True):
        rate_updates = []
        outsider_updates = []
        for g in day.itertuples():
            ev = ah[g.match_id]
            roster = rr[g.match_id]
            seen = counts_map(ev[ev.event_sec < 2700.0])
            for v in roster.itertuples():
                minutes = first_half_minutes(v)
                count = seen.get((v.team_id, v.player_id), ZERO).sum()
                if minutes > 0:
                    rate_updates.append(
                        (v.team_id, v.player_id, v.role, np.array([count, minutes]))
                    )
                else:
                    cnt_zero_exposure += count
            for cut in (15, 30):
                available = active_at(roster, cut)
                future = ev[
                    (ev.event_sec >= 60 * cut) & (ev.event_sec < 60 * (cut + 15))
                ]
                for team, active in available.groupby("team_id"):
                    key = (g.match_id, team, cut)
                    if g.order >= 88:
                        for v in active.itertuples():
                            p = personal[team, v.player_id]
                            h = role[v.role]
                            tr = clubrole[team, v.role]
                            role_rate = (h[0] + 1.0) / (h[1] + 2.0)
                            club_rate = (tr[0] + 180.0 * role_rate) / (tr[1] + 180.0)
                            metarates[(*key, v.player_id)] = (
                                p[0],
                                p[1],
                                club_rate,
                                first_half_minutes(v, cut - 15.0, cut - 2 / 60),
                            )
                        # Outer mass at this boundary and outsider zone use previously completed matches only.
                        h = global_outsider[cut]
                        c = outsider[team, cut]
                        overall_mass = (h[:9].sum() + 1.0) / (h[-1] + 2.0)
                        local_mass = (c[:9].sum() + 500.0 * overall_mass) / (
                            c[-1] + 500.0
                        )
                        overall_zone = norm(h[:9] + 1.0)
                        local_zone = norm(c[:9] + 30.0 * overall_zone)
                    actual = future[future.team_id == team]
                    missed = actual[~actual.player_id.isin(active.player_id)]
                    obs = np.bincount(missed.zone, minlength=9).astype(float)
                    if g.order >= 88:
                        others[key] = (local_mass, local_zone, obs, len(actual))
                    outsider_updates.append((team, cut, np.r_[obs, len(actual)]))
        for t, p, k, stats in rate_updates:
            personal[t, p] += stats
            role[k] += stats
            clubrole[t, k] += stats
        for t, c, s in outsider_updates:
            outsider[t, c] += s
            global_outsider[c] += s
    assert len(metarates) == int(meta.active.sum())
    return metarates, others, cnt_zero_exposure


def top5_credit(probabilities):
    """Selection credit with uniform tie breaking at the fifth rank."""
    values = probabilities.ravel()
    threshold = np.partition(values, -5)[-5]
    above = values > threshold
    tied = values == threshold
    return above.astype(float) + tied * ((5 - above.sum()) / tied.sum())


RECENT_COUNTS = "last_window_joint_counts"
ROLE_SMOOTHED = "recent_zone_shrunk_to_team_role"


def recent_role_zone(history, role_prior, observed, calibration, groups, role_groups):
    """Estimate recent zones without player-specific spatial profiles from prior matches."""
    sizes = history.sum(1, keepdims=True)

    def peer_ratio(group, concentration):
        counts = vector_group_sum(history, group) - history
        expected = vector_group_sum(sizes * role_prior, group) - sizes * role_prior
        has_peers = counts.sum(1) > 0
        ratio = np.ones_like(history)
        prior = norm(expected[has_peers])
        ratio[has_peers] = norm(counts[has_peers] + concentration * prior) / prior
        return ratio

    team_ratio = peer_ratio(groups, 25)
    role_ratio = peer_ratio(role_groups, 15)
    best_loss = float("inf")
    for team_weight in (0, 0.5, 1.0):
        for role_weight in (0, 0.5, 1.0):
            prior = norm(role_prior * team_ratio**team_weight * role_ratio**role_weight)
            for pseudo in (2, 5, 10, 20, 40, 80, 160):
                probability = norm(history + pseudo * prior)
                loss = -(observed[calibration] * np.log(probability[calibration])).sum()
                if loss < best_loss:
                    best_loss = loss
                    best = probability
                    settings = dict(
                        team_weight=team_weight, role_weight=role_weight, pseudo=pseudo
                    )
    return best, settings


def attacking_third_shortlist(models, full, ranges, y, active, query, held, idx, boot):
    """Rank five named actor–zone pairs in zones 6–8; count every attacking-third action."""
    labels = ("pregame", RECENT_COUNTS, ROLE_SMOOTHED, full)
    attacking = slice(6, 9)
    n_named = len(active)
    game_hits = {}
    group_rows = np.flatnonzero(held)
    counts = np.array([y[ranges[g], attacking].sum() for g in group_rows])
    per_match = np.bincount(idx, weights=counts, minlength=67)
    for label in labels:
        hits = []
        for g in group_rows:
            rows = ranges[g]
            named = rows[rows < n_named]
            credit = top5_credit(models[label][named, attacking])
            hits.append(credit @ y[named, attacking].ravel())
        game_hits[label] = np.bincount(idx, weights=hits, minlength=67)
    gain = game_hits[full] - game_hits["pregame"]
    ci = np.quantile((boot @ gain) / (boot @ per_match), [0.025, 0.975])
    contrasts = {}
    for label in labels[:-1]:
        difference = game_hits[full] - game_hits[label]
        pair = (boot @ difference) / (boot @ per_match)
        contrasts[label] = dict(
            gain=float(difference.sum() / counts.sum()),
            pair95=np.quantile(pair, [0.025, 0.975]).tolist(),
        )

    # Freeze the first scoring match by chronological order, then the lowest team ID at 15'.
    example_key = (
        active.loc[
            (active["order"] == 199) & (active.cut == 15), ["game", "team", "cut"]
        ]
        .sort_values("team")
        .iloc[0]
    )
    found = query[
        (query.game == example_key.game)
        & (query.team == example_key.team)
        & (query.cut == 15)
    ]
    assert len(found) == 1
    rows = ranges[found.index[0]]
    named = rows[rows < n_named]
    example = dict(
        match_id=int(example_key.game),
        team_id=int(example_key.team),
        minute=15,
        future_actions=int(y[rows].sum()),
        future_attacking_third_actions=int(y[rows, attacking].sum()),
    )
    for label in ("pregame", full):
        p = models[label][named, attacking]
        # For displaying an actual five-item list only, break exact ties by existing player/zone order.
        places = np.argsort(-p, axis=None, kind="stable")[:5]
        entries = []
        for place in places:
            row, zon = divmod(place, 3)
            r = named[row]
            entries.append(
                dict(
                    player_id=int(active.player.iloc[r]),
                    role=active.role.iloc[r],
                    zone=int(zon + 6),
                    probability=float(p[row, zon]),
                    future_count=int(y[r, zon + 6]),
                )
            )
        example[label] = entries
    return dict(
        definition="Rank five named actor-zone pairs from zones 6,7,8; denominator all target-team attacking-third actions including OTHER. Wyscout x increases toward opponent goal, zone=3*x_band+y_band.",
        actions=int(counts.sum()),
        team_windows_with_attacking_third_action=int(np.count_nonzero(counts)),
        outside_attacking_third_actions=int(y[n_named:][held, attacking].sum()),
        coverage={
            label: float(game_hits[label].sum() / counts.sum()) for label in labels
        },
        gain_fraction=float(gain.sum() / counts.sum()),
        pair95_fraction=ci.tolist(),
        full_vs_baseline_fraction=contrasts,
        first_example=example,
    )


def run(data, destination, by_match):
    raw, a, _ = panel(data)
    rates, others, anomalies = add_rates_and_other(raw, data)
    keys = ["game", "team", "cut"]
    gr = raw.groupby(keys, sort=True).ngroup().to_numpy()
    rgrp = raw.groupby(keys + ["role"], sort=True).ngroup().to_numpy()
    history = a["hist"]
    n = history.sum(1, keepdims=True)

    def select(grid, nll):
        loss = [nll(*c) for c in grid]
        return grid[int(np.argmin(loss))]

    zconfig, zone_models = fit_zone_models(raw, a)
    zp = zone_models["personal_pregame"]
    zb = zone_models["self_only"]
    zteam = zone_models["teammates"]
    zfull = zone_models["self_and_teammates"]
    act = raw.active.to_numpy()
    active = raw[act].reset_index(drop=True)
    gi = gr[act]
    ni = n[act, 0]
    query = (
        active[keys + ["block"]]
        .drop_duplicates()
        .sort_values(keys)
        .reset_index(drop=True)
    )
    ng = len(query)
    assert gi.max() + 1 == ng
    ordered = list(query[keys].itertuples(index=False, name=None))
    assert all(
        tuple(row) == ordered[j]
        for row, j in zip(active[keys].itertuples(index=False, name=None), gi)
    )
    outsider = [others[q] for q in ordered]
    po = np.array([v[0] for v in outsider])
    zo = np.stack([v[1] for v in outsider])
    yo = np.stack([v[2] for v in outsider])
    total = np.array([v[3] for v in outsider])
    c, m, rr, recent_exp = np.array(
        [rates[q] for q in active[keys + ["player"]].itertuples(index=False, name=None)]
    ).T
    counts = a["outcome"][act].sum(1)
    assert np.array_equal(total, np.bincount(gi, weights=counts) + yo.sum(1))

    def actorprob(rawrate):
        return (
            (1 - po[gi]) * rawrate / np.bincount(gi, weights=rawrate, minlength=ng)[gi]
        )

    def rate_loss(rawrate):
        mask = active.block.eq("cal").to_numpy()
        return -np.dot(counts[mask], np.log(actorprob(rawrate)[mask]))

    def pre_rate(s):
        return (c + s * rr) / (m + s)

    pre_s = select(
        [(s,) for s in (20, 45, 90, 180, 360, 720)], lambda s: rate_loss(pre_rate(s))
    )[0]
    rp = pre_rate(pre_s)

    def new_rate(s):
        return rp if s == 0 else (ni + s * rp) / (recent_exp + s)

    live_s = select(
        [(s,) for s in (0, 5, 10, 20, 40, 80, 160)], lambda s: rate_loss(new_rate(s))
    )[0]
    af = actorprob(new_rate(live_s))
    ap = actorprob(rp)
    y = np.vstack((a["outcome"][act], yo))
    g_all = np.r_[gi, np.arange(ng)]

    def joint(aw, zw):
        return np.r_[aw, po][:, None] * np.vstack((zw[act], zo))

    models = {
        "uniform_person_role_zone": joint(actorprob(np.ones(len(gi))), a["role"]),
        "role_rates_role_zone": joint(actorprob(rr), a["role"]),
        "pregame": joint(ap, zp),
        "recent_actor_only": joint(af, zp),
        "recent_zone_only": joint(ap, zb),
        "recent_actor_and_own_zone": joint(af, zb),
        "recent_actor_and_team_zone": joint(af, zteam),
        "recent_actor_and_teammates_and_own_zone": joint(af, zfull),
    }
    # Map previously observed players onto today's query-time support; an exited
    # player contributes only to the pooled OTHER category.
    other_recent_counts = np.zeros((ng, 9))
    np.add.at(other_recent_counts, gr[~act], history[~act])
    recent_counts = np.vstack((history[act], other_recent_counts))
    np.testing.assert_array_equal(
        np.bincount(g_all, weights=recent_counts.sum(1)),
        np.bincount(gr, weights=n[:, 0]),
    )
    smoothed_counts = recent_counts + 0.5
    models[RECENT_COUNTS] = (
        smoothed_counts
        / np.bincount(g_all, weights=smoothed_counts.sum(1))[g_all, None]
    )
    role_zone, role_settings = recent_role_zone(
        history, a["role"], a["outcome"], raw.block.eq("cal").to_numpy(), gr, rgrp
    )
    # Use exactly the reference actor rates and OTHER distribution in this comparison.
    models[ROLE_SMOOTHED] = joint(af, role_zone)
    full = "recent_actor_and_own_zone"  # reference, fixed before scoring
    reference = models[full]
    p_z = vector_group_sum(reference, g_all)
    p_i = reference.sum(1, keepdims=True)
    models["same_marginals_without_person_zone_dependency"] = p_i * p_z
    keep_role = np.r_[rgrp[act], rgrp.max() + 1 + np.arange(ng)]
    role_cond = norm(vector_group_sum(reference, keep_role))
    models["same_role_zone_and_person_marginals"] = p_i * role_cond
    for v in (
        "same_marginals_without_person_zone_dependency",
        "same_role_zone_and_person_marginals",
    ):
        np.testing.assert_allclose(vector_group_sum(models[v], g_all), p_z, atol=1e-12)
        np.testing.assert_allclose(models[v].sum(1), p_i[:, 0], atol=1e-12)
    ranges = [np.flatnonzero(g_all == k) for k in range(ng)]
    held = (query.block == "score").to_numpy()
    games, idx = np.unique(query.game[held], return_inverse=True)
    assert len(games) == 67 and sum(held) == 268
    denom = np.bincount(idx, weights=total[held], minlength=67)
    boot = np.random.default_rng(19122026).multinomial(
        67, np.full(67, 1 / 67), size=5000
    )
    game_results = {}
    metric_names = ["person_nll", "zone_given_person_nll", "joint_nll", "top5_coverage"]
    results = {}
    for label, p in models.items():
        assert (p > 0).all()
        np.testing.assert_allclose(
            np.bincount(g_all, weights=p.sum(1)), np.ones(ng), atol=1e-10
        )
        pi = p.sum(1)
        person = np.bincount(g_all, weights=-np.log(pi) * y.sum(1))
        zone = np.bincount(g_all, weights=-(np.log(p / pi[:, None]) * y).sum(1))
        loss = np.bincount(g_all, weights=-(np.log(p) * y).sum(1))
        np.testing.assert_allclose(loss, person + zone, atol=1e-8)
        hits = []
        # Includes OTHER-region among selectable categories; ties fractionally allocated.
        for u in ranges:
            chosen = top5_credit(p[u])
            hits.append(chosen @ y[u].ravel())
        work = np.stack([person, zone, loss, hits])
        game_results[label] = np.stack(
            [np.bincount(idx, weights=col[held], minlength=67) for col in work]
        )
        values = game_results[label].sum(1) / denom.sum()
        results[label] = dict(zip(metric_names, map(float, values)))

    def improve(old, new):
        gain = game_results[old] - game_results[new]
        gain[-1] *= -1
        ratio = (boot @ gain.T) / (boot @ denom)[:, None]
        pts = gain.sum(1) / denom.sum()
        ci = np.quantile(ratio, [0.025, 0.975], axis=0)
        return {
            k: [float(pt), float(lo), float(hi)]
            for k, pt, lo, hi in zip(metric_names, pts, *ci)
        }

    contrasts = {}
    for old, new in [
        ("role_rates_role_zone", "pregame"),
        ("pregame", "recent_actor_only"),
        ("pregame", "recent_zone_only"),
        ("pregame", full),
        (RECENT_COUNTS, full),
        (ROLE_SMOOTHED, full),
        ("recent_actor_and_team_zone", "recent_actor_and_teammates_and_own_zone"),
        ("same_marginals_without_person_zone_dependency", full),
        ("same_role_zone_and_person_marginals", full),
    ]:
        contrasts[new + "_over_" + old] = improve(old, new)
    if by_match is not None:
        np.savez_compressed(
            by_match,
            model_labels=np.array(list(game_results)),
            metrics=np.array(metric_names),
            match_ids=games,
            metric_totals=np.stack(list(game_results.values())),
            actions=denom,
        )
    out = dict(
        protocol="First-half minute 15 and 30. Every known-team qualifying action in next 15 minutes in 266-match training prefix, any actor outside initial active roster mapped to OTHER with 9 possible zones. Forecast per team's action across window; no claim to predict total number or order of touches. 88 warmup/111 shrinkage tuning/last 67 scored. Pregame profiles online through strictly earlier UTC date. Score per touch, bootstrap by match.",
        score_sample={
            "games": 67,
            "team_windows": int(held.sum()),
            "all_actions": int(denom.sum()),
            "outside_actions": int(yo[held].sum()),
            "outside_fraction": float(yo[held].sum() / denom.sum()),
            "action_weighted_mean_predicted_outside_prob": float(
                np.average(po[held], weights=total[held])
            ),
            "empty_team_windows": int((total[held] == 0).sum()),
            "initial_candidates": int(held[gi].sum()),
            "initial_candidates_with_zero_target_actions": int(
                (held[gi] & (counts == 0)).sum()
            ),
            "anomaly_zero_exposure_touch_counts_training_all": float(anomalies),
        },
        choices=dict(
            z_prior=zconfig["personal_prior"],
            teammate_weights=zconfig["team_all_role_weights"],
            z_self=zconfig["self_pseudo"][0],
            z_self_and_team=zconfig["self_plus_teammates_pseudo"][0],
            actor_history_prior_minutes=pre_s,
            actor_live_prior_minutes=live_s,
            last_window_joint_counts_pseudo_per_cell=0.5,
            recent_zone_shrunk_to_team_role=role_settings,
        ),
        attacking_third_shortlist=attacking_third_shortlist(
            models, full, ranges, y, active, query, held, idx, boot
        ),
        scores=results,
        contrasts=contrasts,
    )
    destination.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="England_train directory with actions.parquet and onpitch.parquet",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    parser.add_argument(
        "--by-match",
        type=Path,
        help="Optional NPZ destination for paired match-level statistics",
    )
    args = parser.parse_args()
    run(args.data, args.out, args.by_match)

"""Correct the predicted team zone distribution for a 15-minute future window."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gate_lanes import frozen_gate_lanes
from teammate_histories import historical_lanes
from window_joint import add_rates_and_other, top5_credit
from window_roles import norm, panel

# In units of team actions. If two settings tie exactly, keep the simpler one.
GRID = (np.inf, 1500.0, 600.0, 250.0, 100.0, 40.0, 15.0)
DESIGNS = (("lane", False), ("nine_zones", False), ("lane", True), ("nine_zones", True))
METRICS = ("joint_nll", "team_zone_nll", "actor_nll", "attacking_third_top5_named")


def name(design):
    margin, keep_actor = design
    return margin + ("_keep_actor" if keep_actor else "_fixed_actor_given_cell")


def encoded(k):
    return "infinity" if np.isinf(k) else float(k)


def safe_log(p):
    # Structural zero rows pad teams with fewer than the maximum number of players.
    return np.log(np.where(p > 0, p, 1.0))


def forecast_table(data, gate_paths, reference):
    meta, a, _ = panel(data)
    history = historical_lanes(data, meta)
    np.testing.assert_allclose(history.sum(1), a["entire"].reshape(-1, 3, 3).sum(1))
    prior = norm(a["entire"] + 20 * a["role"])
    seen = a["hist"]
    depth = (seen + 64 * prior).reshape(-1, 3, 3)
    depth /= depth.sum(1, keepdims=True)
    rates, outside, _ = add_rates_and_other(meta, data)
    fields = ["game", "team", "cut"]
    act = meta.active.to_numpy()
    active = meta[act]
    q = (
        active[fields + ["order"]]
        .drop_duplicates()
        .sort_values(fields)
        .reset_index(drop=True)
    )
    qid = meta.groupby(fields, sort=True).ngroup().to_numpy()
    ix = qid[act]
    slot = active.groupby(fields, sort=True).cumcount().to_numpy()
    n_named = int(slot.max() + 1)
    n = len(q)
    assert all(
        tuple(row) == tuple(q.loc[g, fields])
        for row, g in zip(active[fields].to_numpy(), ix)
    )
    outsiders = [outside[k] for k in q[fields].itertuples(index=False, name=None)]
    other_mass = np.array([v[0] for v in outsiders])
    other_zone = np.stack([v[1] for v in outsiders])
    outcomes = np.zeros((n, n_named + 1, 9))
    outcomes[ix, slot, :] = a["outcome"][act]
    outcomes[:, -1, :] = np.stack([v[2] for v in outsiders])
    np.testing.assert_array_equal(outcomes.sum((1, 2)), [v[3] for v in outsiders])
    club_counts = np.zeros((n, 9))
    np.add.at(club_counts, qid, seen)
    touch, minutes, role_rate, exp = np.array(
        [
            rates[key]
            for key in active[fields + ["player"]].itertuples(index=False, name=None)
        ]
    ).T
    settings = reference["choices"]
    p0, p1 = (
        settings["actor_history_prior_minutes"],
        settings["actor_live_prior_minutes"],
    )
    pre_rate = (touch + p0 * role_rate) / (minutes + p0)
    rate = (seen[act].sum(1) + p1 * pre_rate) / (exp + p1)
    actor = rate * (1 - other_mass[ix]) / np.bincount(ix, weights=rate)[ix]
    tables = {}
    for tag, path in gate_paths.items():
        gate = json.loads(path.read_text())["calibration"]["trainable"]["lane_gate"]
        lanes = frozen_gate_lanes(
            prior, seen, history, meta.role.to_numpy(), {"lane_gate": gate}, "lane_gate"
        )
        z = (depth * lanes[:, None, :]).reshape(-1, 9)
        joint = np.zeros_like(outcomes)
        joint[ix, slot, :] = actor[:, None] * z[act]
        joint[:, -1, :] = other_mass[:, None] * other_zone
        np.testing.assert_allclose(joint.sum((1, 2)), 1.0, rtol=0, atol=1e-12)
        if np.any((joint == 0) & (outcomes > 0)):
            raise ValueError("Observed event outside a positive prediction cell")
        tables[tag] = joint
    return q, tables, outcomes, club_counts


def club_rebalance(anchor, history, k, design):
    if np.isinf(k):
        return anchor
    order, keep = design
    # Anchor and final table include OTHER. Named players absent at cutoff
    # can only enter this pooled row in the future.
    if order == "lane":
        p = anchor.reshape(*anchor.shape[:2], 3, 3).sum(2)
        counts = history.reshape(-1, 3, 3).sum(1)
    else:
        p = anchor
        counts = history
    original = p.sum(1)
    target = (counts + k * original) / (counts.sum(1, keepdims=True) + k)
    result = p * (target / original)[:, None, :]
    if keep:
        fixed_row = p.sum(2, keepdims=True)
        # IPF is the KL projection onto both prescribed margins and preserves
        # actor-by-cell odds ratios. Unused padding rows stay exactly zero.
        for _ in range(2000):
            estimated = result.sum(2, keepdims=True)
            if np.max(np.abs(estimated - fixed_row)) < 1e-11:
                break
            ratio = np.divide(
                fixed_row, estimated, out=np.ones_like(fixed_row), where=fixed_row > 0
            )
            result *= ratio
            result *= (target / result.sum(1))[:, None, :]
        else:
            raise RuntimeError("Actor/zone balancing did not converge")
        np.testing.assert_allclose(
            result.sum(2), fixed_row[:, :, 0], rtol=0, atol=1.1e-11
        )
    np.testing.assert_allclose(result.sum(1), target, rtol=0, atol=1e-12)
    if order == "nine_zones":
        return result
    # Preserve anchor depth given player and lane. Without the row constraint
    # the common lane multiplier also preserves actor given any nine-zone cell.
    weight = np.divide(result, p, out=np.ones_like(p), where=p > 0)
    return (anchor.reshape(*anchor.shape[:2], 3, 3) * weight[:, :, None, :]).reshape(
        anchor.shape
    )


def metrics(p, y):
    np.testing.assert_allclose(p.sum((1, 2)), 1.0, rtol=0, atol=1e-10)
    assert np.all(p[y > 0] > 0)
    zone_y, actor_y = y.sum(1), y.sum(2)
    return np.stack(
        [
            -(y * safe_log(p)).sum((1, 2)),
            -(zone_y * safe_log(p.sum(1))).sum(1),
            -(actor_y * safe_log(p.sum(2))).sum(1),
            np.array(
                [top5_credit(pj[:-1, 6:]) @ yj[:-1, 6:].ravel() for pj, yj in zip(p, y)]
            ),
        ],
        axis=1,
    )


def run(a):
    cal_fit = json.loads(a.calendar_gate.read_text())
    assert (
        cal_fit["fit_matches"] == 52
        and cal_fit["fit_date_range_utc"][-1] == "2017-11-29"
    )
    q, tables, y, history = forecast_table(
        a.data,
        dict(early=a.calendar_gate, full=a.gate),
        json.loads(a.joint.read_text()),
    )
    tune = q.order.between(88 + 52, 198).to_numpy()
    held = q.order.ge(199).to_numpy()
    assert q.game[tune].nunique() == 59 and q.game[held].nunique() == 67
    check = y[tune]
    denominator = check.sum()
    choices = {}
    grid_scores = {}
    for design in DESIGNS:
        label = name(design)
        losses = []
        for k in GRID:
            p = club_rebalance(tables["early"][tune], history[tune], k, design)
            losses.append(float(-(check * safe_log(p)).sum() / denominator))
        winner = np.argmin(losses)
        choices[label] = GRID[winner]
        grid_scores[label] = losses
    selected = min(choices, key=lambda tag: min(grid_scores[tag]))
    anchor = tables["full"][held]
    observed = y[held]
    pmap = {"person_gate_anchor": anchor}
    for d in DESIGNS:
        label = name(d)
        pmap[label] = club_rebalance(anchor, history[held], choices[label], d)
    # A common concentration comparable to one team window gives a matched
    # comparison in which only the actor-margin constraint differs.
    for keep in (False, True):
        key = "diagnostic_k100_" + name(("nine_zones", keep))
        pmap[key] = club_rebalance(anchor, history[held], 100.0, ("nine_zones", keep))
    counts = observed.sum((1, 2))
    attack = observed[:, :, 6:].sum((1, 2))
    games, grp = np.unique(q.game[held], return_inverse=True)

    def gamesum(x):
        return np.stack(
            [np.bincount(grp, weights=z, minlength=len(games)) for z in x.T], axis=1
        )

    den = gamesum(np.stack([counts, counts, counts, attack], axis=1))
    per = {k: gamesum(metrics(p, observed)) for k, p in pmap.items()}
    scores = {
        k: dict(zip(METRICS, (v.sum(0) / den.sum(0)).tolist())) for k, v in per.items()
    }
    old = json.loads(a.original_scores.read_text())["scores"]["lane_gate"]
    for m, field in (
        ("joint_nll", "joint_nll"),
        ("attacking_third_top5_named", "top5_attacking_third_named"),
    ):
        np.testing.assert_allclose(
            scores["person_gate_anchor"][m], old[field], rtol=0, atol=1e-12
        )
    boot = np.random.default_rng(19122026).multinomial(
        len(games), np.full(len(games), 1 / len(games)), 5000
    )
    pairs = [(name(d), "person_gate_anchor") for d in DESIGNS]
    pairs.extend(
        (name((cell, True)), name((cell, False))) for cell in ("lane", "nine_zones")
    )
    common = tuple(
        "diagnostic_k100_" + name(("nine_zones", keep)) for keep in (False, True)
    )
    pairs.extend(
        [
            (common[0], "person_gate_anchor"),
            (common[1], "person_gate_anchor"),
            (common[1], common[0]),
        ]
    )
    contrasts = {}
    for newer, older in pairs:
        delta = (per[newer] - per[older]) * np.array([-1, -1, -1, 1])
        lo, hi = np.quantile((boot @ delta) / (boot @ den), [0.025, 0.975], axis=0)
        contrasts[f"{newer}_over_{older}"] = {
            m: dict(gain=float(point), paired_match_95=[float(l), float(h)])
            for m, point, l, h in zip(METRICS, delta.sum(0) / den.sum(0), lo, hi)
        }
        if older == "person_gate_anchor" and newer.endswith("fixed_actor_given_cell"):
            np.testing.assert_allclose(delta[:, 0], delta[:, 1], rtol=0, atol=1e-8)
        if older == "person_gate_anchor" and newer.endswith("keep_actor"):
            np.testing.assert_allclose(delta[:, 2], 0, rtol=0, atol=1e-7)
    result = dict(
        design="Exploratory team-spatial aggregation correction on the England 266-game training extract. Same two first-half team windows, 15-min lookback with 2-s embargo, future 15 minutes of qualifying actions. Team recent counts include players who appeared in history but exited before forecast. Anchor sums already reflect personal and club/role pregame history and player-specific live adaptation. OTHER is an ordinary positive actor row. Unconstrained column scaling can change all actor shares, including OTHER; IPF keeps each share exactly. Athlete-specific depth given lane retained for both lane-only updates. No regression on target matches.",
        selection="All choices fixed by joint per-action NLL in 59 games held out from a 52-game preliminary English gate fit. Final 67 previously examined games use the fully refit 111-game gate, without retuning the team correction. Previously established input forms and shared hyperparameters were reused. Pointwise 95% intervals resample full matches, 5000 draws.",
        inputs={k: str(v) for k, v in vars(a).items() if k != "out"},
        sample=dict(
            warmup_games=88,
            preliminary_gate_fit=52,
            team_calibration_games=59,
            scored_games=len(games),
            team_windows=int(held.sum()),
            actions=int(counts.sum()),
            attacking_third_actions=int(attack.sum()),
            other_actions=int(observed[:, -1].sum()),
            team_calibration_actions=int(denominator),
        ),
        concentration_grid=[encoded(k) for k in GRID],
        team_calibration_joint_nll=grid_scores,
        concentrations={k: encoded(v) for k, v in choices.items()},
        primary_validation_choice=selected,
        matched_concentration_diagnostic="K=100 comparison has identical nine-zone targets for both models. It is a secondary fixed-strength comparison and never competes in model selection.",
        scores=scores,
        contrasts=contrasts,
        per_match=[
            dict(
                match_id=int(g),
                all_actions=int(den[i, 0]),
                attacking_actions=int(den[i, -1]),
                numerators={
                    label: dict(zip(METRICS, arrays[i].tolist()))
                    for label, arrays in per.items()
                },
            )
            for i, g in enumerate(games)
        ],
    )
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for param in ("data", "gate", "calendar-gate", "joint", "original-scores", "out"):
        cli.add_argument("--" + param, type=Path, required=True)
    run(cli.parse_args())

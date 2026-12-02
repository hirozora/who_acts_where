"""Replay English calendar-cutoff association models on the existing December 2017 French and German panels."""

import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from association_replay import scale_to_gate
from gate_lanes import frozen_gate_lanes
from germany_methods import actor_rates, exposures, germany_games, outside_forecast
from team_region_demand import metrics
from transfer_zones import (
    CUTOFFS,
    SCORE,
    ZERO,
    by_player,
    manifest_games,
    permitted_prefix,
)
from window_axis_shrinkage import joint_z, two_marginal_z
from window_roles import active_at, norm


def conditional(known, keys, seen, history, team_roles, roles, gates, axes):
    group = np.stack(
        [
            norm(team_roles[k[0], r] + 60 * norm(roles[r] + 1))
            for k, r in zip(keys, known.role)
        ]
    )
    h = np.zeros((len(keys), 1 + max(len(history[k]) for k in keys), 3, 3))
    for j, key in enumerate(keys):
        if history[key]:
            h[j, 1 : len(history[key]) + 1] = np.stack(history[key]).reshape(-1, 3, 3)
    pre = norm(h.sum(1).reshape(-1, 9) + 20 * group)
    first = axes["lane_first"]
    two = axes["two_marginal"]
    depth = (seen + first["within"] * pre).reshape(-1, 3, 3)
    depth /= depth.sum(1, keepdims=True)
    lane = frozen_gate_lanes(
        pre, seen, h.sum(2), known.role.to_numpy(), gates, "lane_gate"
    )
    return dict(
        gate=(depth * lane[:, None]).reshape(-1, 9),
        pregame=pre,
        fixed_lane_depth=joint_z(pre, seen, first["marginal"], first["within"], "lane"),
        two_marginal=two_marginal_z(pre, seen, two["lane"], two["depth"]),
    )


def panel(data, fixtures, gates, axes):
    ids = {m for _, m in fixtures}
    e = permitted_prefix(
        data / "actions.parquet",
        ids,
        ["team_id", "player_id", "period", "event_sec", "zone", "actor_role"],
    )
    e = e[(e.period == "1H") & (e.event_sec < 2700)]
    assert e.zone.between(0, 8).all() and (e.event_sec >= 0).all()
    events = dict(tuple(e.groupby("match_id")))
    r = permitted_prefix(
        data / "onpitch.parquet",
        ids,
        ["team_id", "player_id", "start", "sub_end", "card_period", "card_sec", "role"],
    )
    rosters = dict(tuple(r.groupby("match_id")))
    rates = defaultdict(lambda: np.zeros(2))
    roles, team_roles = [defaultdict(lambda: np.zeros(9)) for _ in range(2)]
    history = defaultdict(list)
    other = defaultdict(lambda: np.zeros(10))
    windows = []
    for day, matches in groupby(fixtures, key=lambda v: v[0]):
        today = [m for _, m in matches]
        updates = []
        for m in today:
            ev, roster = events[m], rosters[m]
            t = ev.event_sec
            for sec in CUTOFFS:
                known = active_at(roster, sec / 60).sort_values(
                    ["team_id", "player_id"]
                )
                keys = list(zip(known.team_id, known.player_id))
                after = by_player(ev[(t >= sec) & (t < sec + 900)])
                if day >= SCORE:
                    before = by_player(ev[(t >= sec - 900) & (t < sec - 2)])
                    seen = np.stack([before.get(k, ZERO) for k in keys])
                    y = np.stack([after.get(k, ZERO) for k in keys])
                    zones = conditional(
                        known, keys, seen, history, team_roles, roles, gates, axes
                    )
                    rate = actor_rates(known, sec, seen, rates, 90, 80)
                for team in known.team_id.unique():
                    missing = ZERO.copy()
                    n = 0
                    for k, count in after.items():
                        if k[0] == team:
                            n += int(count.sum())
                            if k not in keys:
                                missing += count
                    updates.append((team, sec, np.r_[missing, n]))
                    if day < SCORE:
                        continue
                    ix = known.team_id.to_numpy() == team
                    po, zo = outside_forecast(other["all", sec], other[team, sec])
                    actor = (1 - po) * norm(rate[ix])
                    counts = np.vstack([y[ix], missing])
                    assert counts.sum() == n
                    tables = {
                        k: np.vstack([actor[:, None] * z[ix], po * zo])
                        for k, z in zones.items()
                    }
                    windows.append((m, counts, tables))
        for team, sec, v in updates:
            other["all", sec] += v
            other[team, sec] += v
        for m in today:
            exposures(rosters[m], events[m], rates, roles, team_roles, history)
    return windows


def pack(cells):
    # Padding precedes the last OTHER row, leaving named active rows aligned across models.
    p = np.zeros((len(cells), max(len(v) for v in cells), 9))
    for i, v in enumerate(cells):
        p[i, : len(v) - 1] = v[:-1]
        p[i, -1] = v[-1]
    return p


def assessment(windows, reference):
    model_names = list(windows[0][2])
    y = pack([r[1] for r in windows])
    seed = {k: pack([r[2][k] for r in windows]) for k in model_names}
    gate = seed["gate"]
    games, ix = np.unique([r[0] for r in windows], return_inverse=True)
    den = np.stack(
        [
            np.bincount(ix, weights=y.sum((1, 2))),
            np.bincount(ix, weights=y[:, :, 6:].sum((1, 2))),
        ],
        axis=1,
    )
    boot = np.random.default_rng(19122026).multinomial(
        len(games), np.full(len(games), 1 / len(games)), 5000
    )
    values = {}
    scores = {}
    checks = {}
    fields = ("joint_nll", "attacking_third_top5")
    for k, v in seed.items():
        pred, checks[k] = scale_to_gate(v, gate)
        if k == "gate":
            np.testing.assert_allclose(pred, gate, rtol=0, atol=1e-13)
            pred = gate
        stats = metrics(pred, y)[:, [0, 3]]
        values[k] = np.stack([np.bincount(ix, weights=x) for x in stats.T], axis=1)
        scores[k] = dict(zip(fields, (values[k].sum(0) / den.sum(0)).tolist()))
    for field, archived in [
        ("joint_nll", "joint_nll_including_other"),
        ("attacking_third_top5", "named_top5_attacking_third"),
    ]:
        np.testing.assert_allclose(
            scores["gate"][field],
            reference["scores"]["calendar_lane_gate"][archived],
            rtol=0,
            atol=1e-12,
        )
    assert reference["counts"]["all_actions"] == den[:, 0].sum()
    assert reference["counts"]["attacking_third_actions"] == den[:, 1].sum()
    pairs = {}
    for new, old in (
        ("gate", "pregame"),
        ("fixed_lane_depth", "pregame"),
        ("two_marginal", "pregame"),
        ("gate", "fixed_lane_depth"),
        ("gate", "two_marginal"),
    ):
        gain = (values[new] - values[old]) * np.array([-1, 1])
        low, high = np.quantile((boot @ gain) / (boot @ den), [0.025, 0.975], axis=0)
        pairs[new + "_over_" + old] = {
            k: dict(gain=float(v), paired_match_95=[float(a), float(b)])
            for k, v, a, b in zip(fields, gain.sum(0) / den.sum(0), low, high)
        }
    return dict(
        sample=dict(
            matches=len(games),
            team_windows=len(windows),
            actions=int(den[:, 0].sum()),
            attacking_third_actions=int(den[:, 1].sum()),
            other_actions=int(y[:, -1].sum()),
        ),
        checks=checks,
        scores=scores,
        paired_gains=pairs,
    )


def run(a):
    cal = json.loads(a.calendar_gate.read_text())
    assert cal["fit_matches"] == 52 and cal["fit_date_range_utc"][1] == "2017-11-29"
    gates = cal["calibration"]["trainable"]
    axes = json.loads(a.axis.read_text())["choices"]
    assert axes["two_marginal"] == dict(lane=10, depth=36) and axes[
        "lane_first"
    ] == dict(marginal=10, within=64)
    assert a.fr_manifest.name == "France_nontest.json"
    result = dict(
        design="Post-hoc association replay in two previously examined December 2017 panels. Identical named actor and team nine-zone forecast marginals and identical nine OTHER cells in every competing table. IPF retains each named table's original cross-product odds ratios. English calendar gate fitted on 52 source games through November 29. All shared prior forms, other hyperparameters and fixed lateral/depth strengths are previously chosen settings. No French/German fitting. December outcomes only used for scoring and strictly later dates' rolling priors. Game-clustered 5000 paired pointwise percentile bootstrap draws, seed 19122026.",
        inputs={k: str(v) for k, v in vars(a).items() if k != "out"},
    )
    for name, fixtures, data, ref in (
        ("France", manifest_games(a.fr_manifest), a.fr_data, a.fr_reference),
        ("Germany", germany_games(a.de_manifest), a.de_data, a.de_reference),
    ):
        assert all("2017-08-01" <= day < "2018-01-01" for day, _ in fixtures)
        windows = panel(data, fixtures, gates, axes)
        result[name] = assessment(windows, json.loads(ref.read_text()))
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for v in (
        "calendar-gate",
        "axis",
        "fr-manifest",
        "fr-data",
        "fr-reference",
        "de-manifest",
        "de-data",
        "de-reference",
        "out",
    ):
        cli.add_argument("--" + v, type=Path, required=True)
    run(cli.parse_args())

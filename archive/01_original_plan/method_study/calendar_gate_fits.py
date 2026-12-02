"""Freeze the two English lane fits using only games played before December 2017."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gate_ablations import fit_control
from gate_lanes import gate_features
from window_roles import FIELDS, ROSTER, ZERO, active_at, counts_map, norm


def calendar_training_rows(data):
    # Filter event payloads on disk. Select roster rows for the same games.
    end = int(pd.Timestamp("2017-12-01", tz="UTC").timestamp())
    a = pd.read_parquet(data / "actions.parquet", columns=FIELDS,
                        filters=[("kickoff", "<", end), ("period", "==", "1H")])
    games = a[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"]).reset_index(drop=True)
    games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    assert len(games) == 140 and games.day.iloc[-1] == "2017-11-29"
    assert games.day.iloc[87] < games.day.iloc[88]
    rosters = pd.read_parquet(data / "onpitch.parquet", columns=ROSTER,
                              filters=[("match_id", "in", games.match_id.tolist())])
    ef = dict(tuple(a.groupby("match_id")))
    rf = dict(tuple(rosters.groupby("match_id")))
    personal = defaultdict(list)
    role_total, team_role = [defaultdict(lambda: np.zeros(9)) for _ in range(2)]
    priors, current, histories, roles, targets, dates = [], [], [], [], [], []
    for day, day_games in games.groupby("day", sort=True):
        increments = []
        for order, game in day_games.iterrows():
            e, r = ef[game.match_id], rf[game.match_id]
            role_in_game = dict(zip(zip(e.team_id, e.player_id), e.actor_role))
            increments.extend((key, role_in_game[key], count)
                              for key, count in counts_map(e[e.event_sec < 2700]).items())
            if order < 88:
                continue
            for minute in (15, 30):
                sec = minute * 60
                prefix = e[e.event_sec.between(sec - 900, sec - 2, inclusive="left")]
                obs = counts_map(prefix)
                active = active_at(r, minute)
                roster_keys = set(zip(active.team_id, active.player_id))
                role_by_key = dict(zip(zip(prefix.team_id, prefix.player_id), prefix.actor_role))
                role_by_key.update(dict(zip(zip(active.team_id, active.player_id), active.role)))
                y = counts_map(e[e.event_sec.between(sec, sec + 900, inclusive="left")])
                for key in sorted((roster_keys | set(obs))):
                    role = role_by_key[key]
                    role_mean = norm(team_role[key[0], role] + 60 * norm(role_total[role] + 1.))
                    previous = personal[key]
                    prior = norm(sum(previous, ZERO) + 20 * role_mean)
                    priors.append(prior)
                    histories.append([v.reshape(3, 3).sum(0) for v in previous])
                    current.append(obs.get(key, ZERO))
                    targets.append(y.get(key, ZERO) if key in roster_keys else ZERO)
                    roles.append(role)
                    dates.append(day)
        for key, role, count in increments:
            personal[key].append(count)
            role_total[role] += count
            team_role[key[0], role] += count
    hist = np.zeros((len(histories), max(map(len, histories)), 3))
    for i, profile in enumerate(histories):
        if profile:
            hist[i, :len(profile)] = profile
    priors, current, targets = map(np.stack, (priors, current, targets))
    x, names = gate_features(priors, current, hist, np.asarray(roles))["lane_gate"]
    p, c, y = [v.reshape(-1, 3, 3).sum(1) for v in (priors, current, targets)]
    fit = np.asarray(dates) <= "2017-11-24"
    assert len(games.iloc[88:].query("day <= '2017-11-24'")) == 33
    assert len(games.iloc[88:].query("day > '2017-11-24'")) == 19
    return x, names, p, c, y, fit, np.asarray(dates)


def run(data, out):
    x, names, p, c, y, fit, dates = calendar_training_rows(data)
    cal = np.ones(len(dates), dtype=bool)
    configs = {}
    for name in ("lane_gate", "linear_logit"):
        _, configs[name] = fit_control(x, names, p, c, y, fit, ~fit, cal, loglinear=(name == "linear_logit"))
    report = {
        "english_data": str(data),
        "design": "Calendar-cutoff sensitivity only. Recipes, grid, symmetry, feature definitions, K_depth=64 and other choices originated in previous broader development. Gate coefficients, English standardization, and selection of the ridge penalty use only 52 English matches ending November 29.",
        "warmup_matches": 88, "fit_matches": 52,
        "fit_date_range_utc": [min(dates), max(dates)],
        "inner_train": {"matches": 33, "first_day_utc": min(np.asarray(dates)[fit].tolist()),
                        "last_day_utc": max(np.asarray(dates)[fit].tolist()), "named_target_actions": int(y[fit].sum())},
        "inner_validation": {"matches": 19, "first_day_utc": min(np.asarray(dates)[~fit].tolist()),
                             "last_day_utc": max(np.asarray(dates)[~fit].tolist()), "named_target_actions": int(y[~fit].sum())},
        "calibration": {"trainable": {"lane_gate": configs["lane_gate"]}},
        "fitted": {"linear_logit": configs["linear_logit"]},
    }
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)

"""Score the calendar-restricted English lane gate and logit fits on the same December French panel."""

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from france_methods import (
    BOOT_SEED,
    CUTOFFS,
    SCORE,
    ZERO,
    by_player,
    frozen_gate_lanes,
    gate_features,
    linear_design,
    loss_per_model,
    manifest_games,
    normalize,
    permitted_prefix,
    summarize,
)


def lane_counts(values):
    return values.reshape(-1, 3, 3).sum(1)


def score(a, fit):
    games = manifest_games(a.manifest)
    ids = {k for _, k in games}
    actions = permitted_prefix(
        a.actions, ids, ["team_id", "player_id", "period", "event_sec", "actor_role", "zone"]
    )
    hs = actions[(actions.period == "1H") & (actions.event_sec < 2700)]
    assert (hs.event_sec >= 0).all() and hs.zone.between(0, 8).all()
    events = dict(tuple(hs.groupby("match_id")))
    names = ["team_id", "player_id", "start", "sub_end", "card_period", "card_sec", "role"]
    rosters = dict(tuple(permitted_prefix(a.roster, ids, names).groupby("match_id")))
    role, clubrole, player = [defaultdict(lambda: np.zeros(9)) for _ in range(3)]
    past = defaultdict(list)
    per_match = []
    for day, group in itertools.groupby(games, key=lambda x: x[0]):
        today = [m for _, m in group]
        if day >= SCORE:
            for m in today:
                r, e = rosters[m], events[m]
                game_score = []
                for sec in CUTOFFS:
                    active = r[
                        (r.start <= sec / 60)
                        & (r.sub_end > sec / 60)
                        & ~((r.card_period == 0) & (r.card_sec <= sec))
                    ]
                    assert not active.duplicated(["team_id", "player_id"]).any()
                    prev = by_player(e[(e.event_sec >= sec - 900) & (e.event_sec < sec - 2)])
                    future = by_player(e[(e.event_sec >= sec) & (e.event_sec < sec + 900)])
                    keys = list(zip(active.team_id, active.player_id))
                    historical = np.zeros((len(keys), 1 + max(len(past[k]) for k in keys), 3))
                    prior = []
                    for i, (k, ro) in enumerate(zip(keys, active.role)):
                        team_role = normalize(clubrole[k[0], ro] + 60 * normalize(role[ro] + 1))
                        prior.append(normalize(player[k] + 20 * team_role))
                        if past[k]:
                            historical[i, 1 : len(past[k]) + 1] = np.stack(past[k])
                    p = np.stack(prior)
                    x = np.stack([prev.get(k, ZERO) for k in keys])
                    y = np.stack([future.get(k, ZERO) for k in keys])
                    categories = active.role.to_numpy()
                    gate = frozen_gate_lanes(
                        p, x, historical, categories, fit["calibration"]["trainable"], "lane_gate"
                    )
                    raw, labels = gate_features(p, x, historical, categories)["lane_gate"]
                    params = fit["fitted"]["linear_logit"]
                    assert labels == params["features"]
                    linear_x = (raw - params["centers"]) / params["scales"]
                    linear_x = np.concatenate([np.ones_like(linear_x[..., :1]), linear_x], axis=-1)
                    offset, design = linear_design(linear_x, lane_counts(p), lane_counts(x))
                    linear = softmax(offset + design @ params["weights_with_intercept"], axis=1)
                    # Natural-log gain between the two arms is invariant to the
                    # identical within-lane depth probability in each arm.
                    depth = (x + 64 * p).reshape(-1, 3, 3)
                    depth /= depth.sum(1, keepdims=True)
                    joint = {
                        name: (depth * prob[:, None]).reshape(-1, 9)
                        for name, prob in (("lane_gate", gate), ("linear_logit", linear))
                    }
                    loss = loss_per_model(joint, y)
                    lane_loss = loss_per_model({"lane_gate": gate, "linear_logit": linear}, lane_counts(y))
                    np.testing.assert_allclose(
                        loss["linear_logit"] - loss["lane_gate"],
                        lane_loss["linear_logit"] - lane_loss["lane_gate"],
                        atol=1e-9,
                    )
                    game_score.append((sum(v.sum() for v in future.values()), y.sum(), loss))
                per_match.append(game_score)
        for m in today:
            for (t, p, ro), actions in events[m].groupby(["team_id", "player_id", "actor_role"]):
                c = np.bincount(actions.zone, minlength=9)
                role[ro] += c
                clubrole[t, ro] += c
                player[t, p] += c
            for key, c in by_player(events[m]).items():
                past[key].append(c.reshape(3, 3).sum(0))
    n = len(per_match)
    draws = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), 10000)
    comparison = [("lane_gate", "linear_logit")]
    return {
        "warmup_matches": len(games) - n,
        "scoring_matches": n,
        "combined": summarize(per_match, draws, comparison),
        "by_cutoff_minute": {
            str(sec // 60): summarize([[m[k]] for m in per_match], draws, comparison)
            for k, sec in enumerate(CUTOFFS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "actions", "roster", "fit", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    fit = json.loads(a.fit.read_text())
    assert fit["fit_date_range_utc"][-1] < SCORE and fit["fit_matches"] == 52
    out = {
        "design": "Post-hoc sensitivity on the same France_nontest December 2017 matches, using only calendar-early English coefficients, centers, scales and penalty selection. Historical profiles use French earlier UTC dates. Common K=64 depth at both cutoffs; the paired gain is identical for nine zones and lanes alone.",
        "scoring_period": ["2017-12-01", "2017-12-31"],
        "english_fit": {
            k: fit[k] for k in ("fit_matches", "fit_date_range_utc", "inner_train", "inner_validation")
        },
        "scope": "Feature definitions, forecast architecture and common smoothing recipes were developed previously. Only coefficient fitting, feature scaling, and ridge penalty selection were moved before December.",
        "input": {k: str(getattr(a, k)) for k in ("manifest", "actions", "roster", "fit")},
        "interval": "10,000 paired whole-match percentile bootstrap draws, seed 20260715",
        **score(a, fit),
    }
    a.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

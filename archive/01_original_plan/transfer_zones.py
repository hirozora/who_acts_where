"""Apply the fixed England conditional zone forecast to December 2017 in France.

The only future label is the start zone of a recorded action by a player who
was on the field at the forecast time. The forecast issues a distribution for
every active player and is evaluated at the subsequently observed actor.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


WARMUP, SCORE, STOP = "2017-08-01", "2017-12-01", "2018-01-01"
CUTOFFS = (900, 1800)
ZERO = np.zeros(9)
MODEL_NAMES = ("pregame", "own_recent_9zone", "own_recent_width")
BOOT_SEED = 20260715


def manifest_games(path):
    rows = json.loads(path.read_text())
    assert all(row["league"] == "France" and row["split"] == "nontest" for row in rows)
    games = []
    for row in rows:
        day = datetime.fromtimestamp(row["kickoff"], timezone.utc).date().isoformat()
        if WARMUP <= day < STOP:
            games.append((day, row["match_id"]))
    assert len(games) == len({game for day, game in games})
    return sorted(games)


def permitted_prefix(path, ids, columns):
    # Identify the cutoff using fixture IDs only. Never materialize action or
    # roster rows past the permitted prefix of this time-ordered extract.
    file = pq.ParquetFile(path, pre_buffer=False)
    fixture_ids = file.read(columns=["match_id"]).column(0).to_numpy()
    allowed = np.isin(fixture_ids, list(ids))
    end = int(allowed.sum())
    assert end > 0 and allowed[:end].all() and not allowed[end:].any()
    prefix = next(file.iter_batches(batch_size=end, columns=["match_id", *columns]))
    assert len(prefix) == end
    table = prefix.to_pandas()
    assert set(table.match_id) == ids
    return table


def normalise(values):
    return values / values.sum()


def by_player(events):
    return {(team, player): np.bincount(rows.zone, minlength=9)
            for (team, player), rows in events.groupby(["team_id", "player_id"], sort=False)}


def score_match(events, roster, role, club_role, person):
    scores = np.zeros((2, len(MODEL_NAMES)))
    coverage = np.zeros((2, 2), dtype=int)
    for index, sec in enumerate(CUTOFFS):
        minute = sec / 60
        available = roster[(roster.start <= minute) & (roster.sub_end > minute)
                           & ~((roster.card_period == 0) & (roster.card_sec <= sec))]
        assert not available.duplicated(["team_id", "player_id"]).any()
        history = by_player(events[(events.event_sec >= sec - 900) & (events.event_sec < sec - 2)])
        future = events[(events.event_sec >= sec) & (events.event_sec < sec + 900)]
        outcomes = by_player(future)
        coverage[index, 0] = len(future)
        for row in available.itertuples(index=False):
            key = (row.team_id, row.player_id)
            global_role = normalise(role[row.role] + 1)
            team_role = normalise(club_role[row.team_id, row.role] + 60 * global_role)
            pregame = normalise(person[key] + 20 * team_role)
            recent = history.get(key, ZERO)
            live = normalise(recent + 20 * pregame)
            # zone = 3 * longitudinal third + lateral corridor.
            # Preserve the pregame conditional P(longitudinal third | corridor).
            matrix = pregame.reshape(3, 3)
            pre_width = matrix.sum(0)
            live_width = normalise(recent.reshape(3, 3).sum(0) + 20 * pre_width)
            width_only = ((matrix / pre_width) * live_width).ravel()
            predictions = np.stack((pregame, live, width_only))
            np.testing.assert_allclose(predictions.sum(1), 1., atol=1e-12)
            counts = outcomes.get(key, ZERO)
            scores[index] -= np.log(predictions) @ counts
            coverage[index, 1] += int(counts.sum())
    return scores, coverage


def summarize(scores, coverage, boot):
    n = coverage[:, 1]
    nll = scores.sum(0) / n.sum()
    delta = scores[:, [0]] - scores[:, 1:]
    low, high = np.quantile((boot @ delta) / (boot @ n)[:, None], [.025, .975], axis=0)
    gain = delta.sum(0) / n.sum()
    return {
        "all_future_actions": int(coverage[:, 0].sum()),
        "roster_future_actions": int(n.sum()),
        "nll_per_roster_action": dict(zip(MODEL_NAMES, nll.tolist())),
        "gain_over_pregame_nats": {name: {"estimate": point, "paired_match_95": [lo, hi]}
                                   for name, point, lo, hi in zip(MODEL_NAMES[1:], gain, low, high)},
    }


def run(args):
    games = manifest_games(args.manifest)
    ids = {game for day, game in games}
    actions = permitted_prefix(args.actions, ids, ["team_id", "player_id", "actor_role", "zone",
                                                     "period", "event_sec"])
    roster = permitted_prefix(args.roster, ids, ["team_id", "player_id", "role", "start", "sub_end",
                                                  "card_period", "card_sec"])
    actions = actions[(actions.period == "1H") & (actions.event_sec < 2700)]
    assert actions.zone.between(0, 8).all() and (actions.event_sec >= 0).all()
    assert not actions[["player_id", "team_id", "actor_role", "zone"]].isna().any().any()
    assert set(roster.role) <= {"GK", "DF", "MD", "FW"}
    assert set(actions.actor_role) <= {"GK", "DF", "MD", "FW"}
    actions = dict(tuple(actions.groupby("match_id")))
    roster = dict(tuple(roster.groupby("match_id")))
    role, club_role, person = [defaultdict(lambda: np.zeros(9)) for _ in range(3)]
    scores, coverage, scoring_ids = [], [], []
    for day, group in itertools.groupby(games, key=lambda game: game[0]):
        todays_ids = [match for _, match in group]
        if day >= SCORE:
            for match in todays_ids:
                losses, counts = score_match(actions[match], roster[match], role, club_role, person)
                scores.append(losses)
                coverage.append(counts)
                scoring_ids.append(match)
        # Today's completed first halves become available to subsequent days only.
        for match in todays_ids:
            for (t, p, r), rows in actions[match].groupby(["team_id", "player_id", "actor_role"]):
                counts = np.bincount(rows.zone, minlength=9)
                role[r] += counts
                club_role[t, r] += counts
                person[t, p] += counts
    n = len(scoring_ids)
    scores, coverage = np.stack(scores), np.stack(coverage)
    boot = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), 10000)
    out = {
        "design": "Early within-France local check of a formulation chosen inside England. France_nontest only. Same-league historical profiles roll forward strictly by earlier UTC date. Real actor must be on the roster at cutoff. First-half open-play action starts from the existing extract; per-action natural-log loss, conditional on identity.",
        "warmup_period_utc": [WARMUP, "2017-11-30"], "scoring_period_utc": [SCORE, "2017-12-31"],
        "first_last_match_days": [games[0][0], games[-1][0]], "warmup_matches": len(games) - n,
        "scoring_matches": n, "team_windows": 4 * n, "scoring_match_ids": scoring_ids,
        "inputs": {f: str(getattr(args, f)) for f in ("manifest", "actions", "roster")},
        "cutoffs_seconds": list(CUTOFFS), "duration_seconds": 900, "vision_lag_seconds": 2,
        "pseudo_counts": {"global_role_per_zone": 1, "team_role": 60, "team_person": 20, "live_person": 20},
        "bootstrap": {"resampling_unit": "whole match, both teams and cutoffs together", "replicates": 10000,
                      "seed": BOOT_SEED, "interval": "paired percentile, pointwise"},
        "combined": summarize(scores.sum(1), coverage.sum(1), boot),
        "per_cutoff": {str(sec // 60): summarize(scores[:, k], coverage[:, k], boot)
                       for k, sec in enumerate(CUTOFFS)},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "actions", "roster", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

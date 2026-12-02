"""Forecast the next 15 minutes' on-ball start-zone distribution conditional on player identity.
Only the England_train extract is read. Time and substitution availability are explicit below.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
import pandas as pd

ZERO = np.zeros(9)
FIELDS = [
    "match_id",
    "kickoff",
    "period",
    "event_sec",
    "team_id",
    "player_id",
    "actor_role",
    "zone",
]
ROSTER = [
    "match_id",
    "team_id",
    "player_id",
    "role",
    "start",
    "sub_end",
    "card_period",
    "card_sec",
]


def norm(x):
    return x / x.sum(-1, keepdims=True)


def counts_map(d):
    return {
        (t, p): np.bincount(h.zone, minlength=9).astype(float)
        for (t, p), h in d.groupby(["team_id", "player_id"], sort=False)
    }


def active_at(roster, minute):
    # A player enters only after the substitution minute. A later dismissal or
    # substitution does not alter eligibility at this cutoff.
    return roster[
        (roster.start <= minute)
        & (roster.sub_end > minute)
        & ~((roster.card_period == 0) & (roster.card_sec <= 60 * minute))
    ]


def panel(data):
    raw = pd.read_parquet(data / "actions.parquet", columns=FIELDS)
    roster = pd.read_parquet(data / "onpitch.parquet", columns=ROSTER)
    assert (
        raw.match_id.nunique() == 266
        and len(raw) == 303599
        and raw.zone.between(0, 8).all()
    )
    events = raw[raw.period == "1H"].copy()
    games = (
        raw[["kickoff", "match_id"]]
        .drop_duplicates()
        .sort_values(["kickoff", "match_id"])
        .reset_index(drop=True)
    )
    games["order"] = np.arange(len(games))
    games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
    for a in (88, 199):
        assert games.at[a - 1, "day"] < games.at[a, "day"]
    games_by_id = {i: g for i, g in events.groupby("match_id")}
    roster_by_id = {i: g for i, g in roster.groupby("match_id")}
    player_hist = defaultdict(list)
    role_total = defaultdict(lambda: ZERO.copy())
    club_role = defaultdict(lambda: ZERO.copy())
    rec = []
    arrays = defaultdict(list)
    coverage = defaultdict(Counter)
    for _, day in games.groupby("day", sort=True):
        updates = []
        for game in day.itertuples():
            e = games_by_id[game.match_id]
            r = roster_by_id[game.match_id]
            # Post-game statistics are buffered for use strictly after this UTC day.
            completed_role = {
                (v.team_id, v.player_id): v.actor_role
                for v in e.drop_duplicates(["team_id", "player_id"]).itertuples()
            }
            all_counts = counts_map(e[e.event_sec < 2700])
            updates += [
                (t, p, completed_role[t, p], c) for (t, p), c in all_counts.items()
            ]
            if game.order < 88:
                continue
            block = "score" if game.order >= 199 else "cal"
            for minute in (15, 30):
                sec = 60 * minute
                earlier = e[(e.event_sec >= sec - 900) & (e.event_sec < sec - 2)]
                history = counts_map(earlier)
                known_role = {
                    (v.team_id, v.player_id): v.actor_role
                    for v in earlier.drop_duplicates(
                        ["team_id", "player_id"]
                    ).itertuples()
                }
                future = counts_map(e[(e.event_sec >= sec) & (e.event_sec < sec + 900)])
                # At the query only substitutions already in effect and exact first-half red cards count.
                active = active_at(r, minute)
                # onpitch.role and actor_role come from Wyscout players.role.code2.
                # Exited players may inform teammates through earlier visible events.
                known_role.update(
                    {(v.team_id, v.player_id): v.role for v in active.itertuples()}
                )
                active_keys = set(zip(active.team_id, active.player_id))
                for team in sorted(active.team_id.unique()):
                    # First-half history can contain players who have already left. They still inform team estimates.
                    keys = sorted(
                        (t, p) for (t, p) in active_keys.union(history) if t == team
                    )
                    for t, p in keys:
                        role = known_role[t, p]
                        rec.append(
                            (
                                game.order,
                                game.match_id,
                                team,
                                p,
                                role,
                                minute,
                                block,
                                (t, p) in active_keys,
                            )
                        )
                        role_p = norm(role_total[role] + 1)
                        role_p = norm(club_role[t, role] + 60 * role_p)
                        arrays["role"].append(role_p)
                        arrays["hist"].append(history.get((t, p), ZERO))
                        arrays["outcome"].append(
                            future.get((t, p), ZERO) if (t, p) in active_keys else ZERO
                        )
                        for name, limit in (
                            ("last3", 3),
                            ("last8", 8),
                            ("entire", None),
                        ):
                            entries = player_hist[t, p]
                            subset = entries if limit is None else entries[-limit:]
                            arrays[name].append(
                                np.sum(subset, axis=0) if subset else ZERO
                            )
                    fut_n = sum(
                        int(c.sum()) for (t, p), c in future.items() if t == team
                    )
                    eligible = sum(
                        int(c.sum())
                        for (t, p), c in future.items()
                        if t == team and (t, p) in active_keys
                    )
                    coverage[block]["total_future_actions"] += fut_n
                    coverage[block]["covered_actions"] += eligible
        # A same-day match never contributes to another match's pregame prior.
        for t, p, role, c in updates:
            player_hist[t, p].append(c)
            role_total[role] += c
            club_role[t, role] += c
    meta = pd.DataFrame(
        rec,
        columns=["order", "game", "team", "player", "role", "cut", "block", "active"],
    )
    return meta, {k: np.stack(v) for k, v in arrays.items()}, coverage


def vector_group_sum(x, keys):
    totals = np.zeros((keys.max() + 1, 9))
    np.add.at(totals, keys, x)
    return totals[keys]


def scoreprob(p, y):
    return -(y * np.log(p)).sum(1)


def fit_zone_models(meta, a):
    """Select spatial priors and updates using only the middle 111 matches."""
    y = a["outcome"]
    history = a["hist"]
    n = history.sum(1, keepdims=True)
    cal = (meta.block == "cal").to_numpy()
    group = meta.groupby(["game", "team", "cut"], sort=False).ngroup().to_numpy()
    roles = (
        meta.groupby(["game", "team", "cut", "role"], sort=False).ngroup().to_numpy()
    )

    def select(grid, fun):
        scores = [scoreprob(fun(*v), y)[cal].sum() for v in grid]
        return grid[int(np.argmin(scores))]

    def personprior(key, b):
        return norm(a[key] + b * a["role"])

    pre = select(
        [(k, b) for k in ("last3", "last8", "entire") for b in (5, 20, 50, 100, 200)],
        personprior,
    )
    base = personprior(*pre)

    def ratio(g, smooth):
        observed = vector_group_sum(history, g) - history
        expected = vector_group_sum(n * base, g) - n * base
        enough = observed.sum(1) > 0.5
        ret = np.ones_like(observed)
        e = norm(expected[enough])
        ret[enough] = norm(observed[enough] + smooth * e) / e
        return ret

    team_ratio, role_ratio = ratio(group, 25), ratio(roles, 15)

    def at_team(t, r):
        return norm(base * team_ratio**t * role_ratio**r)

    team = select(
        [(t, r) for t in (0, 0.25, 0.5, 1.0) for r in (0, 0.25, 0.5, 1.0)], at_team
    )
    team_base = at_team(*team)

    def update(prior, b):
        return prior if b == 0 else norm(b * prior + history)

    pseudocounts = [(b,) for b in (0, 5, 10, 20, 40, 80, 160)]
    alone = select(pseudocounts, lambda b: update(base, b))
    own = select(pseudocounts, lambda b: update(team_base, b))
    probs = {
        "role_pregame": a["role"],
        "personal_pregame": base,
        "teammates": team_base,
        "self_only": update(base, *alone),
        "self_and_teammates": update(team_base, *own),
    }
    configs = {
        "personal_prior": pre,
        "team_all_role_weights": team,
        "self_pseudo": alone,
        "self_plus_teammates_pseudo": own,
    }
    return configs, probs


def run(data, destination):
    meta, a, coverage = panel(data)
    configs, probs = fit_zone_models(meta, a)
    y = a["outcome"]
    history = a["hist"]
    n = history.sum(1, keepdims=True)
    test = (meta.block == "score").to_numpy()
    team_base = probs["teammates"]
    support = n[:, 0]
    swap = np.full(len(n), -1, dtype=int)
    # One deterministic alternate from the same team/role on pitch with similar prior 15-min touch count.
    for _, indexes in (
        meta[meta.active].groupby(["game", "team", "cut", "role"]).groups.items()
    ):
        ids = np.array(sorted(indexes))
        for idx in ids:
            peers = ids[ids != idx]
            if len(peers):
                swap[idx] = min(
                    peers,
                    key=lambda j: (abs(support[j] - support[idx]), meta.player.iloc[j]),
                )
    eligible = (swap >= 0) & (support > 0) & (support[swap] > 0)
    actual_idx = np.flatnonzero(eligible)
    others = swap[actual_idx]
    m = np.minimum(n[actual_idx], n[others])
    # Equalize recent evidence mass, then move only observed-vs-expected zone residual.
    concentration = configs["self_plus_teammates_pseudo"][0]
    for model, src in (("matched_self", actual_idx), ("matched_peer", others)):
        z = team_base.copy()
        if concentration > 0:
            peer_post = norm(
                concentration * team_base[src] + m * (history[src] / n[src])
            )
            z[actual_idx] = norm(team_base[actual_idx] * (peer_post / team_base[src]))
        probs[model] = z
    goal = y.sum(1)
    ids, game_index = np.unique(meta.game[test], return_inverse=True)
    assert len(ids) == 67
    ns = len(ids)
    weights = np.random.default_rng(19122026).multinomial(
        ns, np.full(ns, 1 / ns), size=5000
    )
    loss = {k: scoreprob(p, y) for k, p in probs.items()}
    pairs = [
        ("personal_pregame", "role_pregame"),
        ("teammates", "personal_pregame"),
        ("self_only", "personal_pregame"),
        ("self_and_teammates", "teammates"),
        ("self_and_teammates", "personal_pregame"),
    ]
    strata = {
        "all": (test, pairs),
        "15": (test & (meta.cut == 15).to_numpy(), [pairs[3]]),
        "30": (test & (meta.cut == 30).to_numpy(), [pairs[3]]),
        "n0": (test & (support == 0), [pairs[3]]),
        "n1_4": (test & (support >= 1) & (support <= 4), [pairs[3]]),
        "n5_9": (test & (support >= 5) & (support <= 9), [pairs[3]]),
        "n10plus": (test & (support >= 10), [pairs[3]]),
        "swap_same_evidence": (test & eligible, [("matched_self", "matched_peer")]),
    }
    results = {}
    for key, (mask, comparisons) in strata.items():
        active = mask & meta.active.to_numpy()
        scored = active & (goal > 0)
        midx = game_index[scored[test]]

        def bymatch(values):
            return np.bincount(midx, weights=values[scored], minlength=ns)

        total = bymatch(goal)
        n_rows = bymatch(np.ones(len(meta)))
        result = dict(
            active_windows=int(active.sum()),
            scored_windows=int(scored.sum()),
            matches=int((total > 0).sum()),
            actions=int(total.sum()),
            scores={},
            gain={},
        )
        for model in sorted(set(m for pair in comparisons for m in pair)):
            result["scores"][model] = float(loss[model][scored].sum() / total.sum())
        for new, old in comparisons:
            d = loss[old] - loss[new]
            win_avg = np.divide(d, goal, out=np.zeros_like(d), where=goal > 0)
            part = bymatch(d)
            match_weighted = weights @ total
            s = (weights @ part)[match_weighted > 0] / match_weighted[
                match_weighted > 0
            ]
            result["gain"][f"{new}_over_{old}"] = {
                "nll_per_action": float(part.sum() / total.sum()),
                "ci95_match": np.quantile(s, [0.025, 0.975]).tolist(),
                "equal_active_scored_player_window": float(
                    bymatch(win_avg).sum() / n_rows.sum()
                ),
            }
        results[key] = result
    report = {
        "protocol": "Training-only England 266: 88 warmup, 111 tune, 67 held forward within training. Half 1 at minute 15,30 to next 15min. Hist prior-15min embargo2sec. Correct candidate conditional event-weighted.",
        "configs": configs,
        "coverage": coverage,
        "results": results,
    }
    destination.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="England_train directory with actions.parquet and onpitch.parquet",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    args = parser.parse_args()
    run(args.data, args.out)

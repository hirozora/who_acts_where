"""At minute 30, forecast the 30–45 minute zone of an action given its on-pitch actor.

Use the 266-match England_train actions.parquet and onpitch.parquet as explicit inputs.
The first 88 matches initialize historical profiles, 111 select settings, and 67 score.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def normalize(counts):
    return counts / counts.sum(axis=-1, keepdims=True)


def zone_counts(actions):
    return {
        key: np.bincount(group.zone, minlength=9).astype(float)
        for key, group in actions.groupby(["team_id", "player_id"], sort=False)
    }


def panel(actions_path, roster_path):
    events = pd.read_parquet(actions_path, columns=[
        "match_id", "kickoff", "period", "event_sec", "team_id", "player_id", "zone"])
    roster = pd.read_parquet(roster_path, columns=[
        "match_id", "team_id", "player_id", "role", "start", "sub_end", "card_period", "card_sec"])
    games = events[["match_id", "kickoff"]].drop_duplicates().sort_values(["kickoff", "match_id"]).reset_index(drop=True)
    assert len(events) == 303599 and len(games) == 266 and events.zone.between(0, 8).all()
    games["day"] = pd.to_datetime(games.kickoff, unit="s", utc=True).dt.date
    assert all(games.day[i - 1] < games.day[i] for i in (88, 199))
    by_game = dict(tuple(events.loc[events.period == "1H"].groupby("match_id")))
    rosters = dict(tuple(roster.groupby("match_id")))
    zero = np.zeros(9)
    role_totals, club_role_totals, player_totals = [
        defaultdict(lambda: np.zeros(9)) for _ in range(3)]
    arrays = defaultdict(list)
    records = []
    total_targets = [0, 0]
    for _, day in games.groupby("day", sort=True):
        day_updates = []
        for order, game in day.iterrows():
            frame, lineups = by_game[game.match_id], rosters[game.match_id]
            assert not lineups.duplicated(["team_id", "player_id"]).any()
            roles = {(s.team_id, s.player_id): s.role for s in lineups.itertuples()}
            t = frame.event_sec
            completed = zone_counts(frame.loc[(t >= 0) & (t < 2700)])
            day_updates.extend((key, roles[key], v) for key, v in completed.items() if key in roles)
            if order < 88:
                continue
            # Equal 898-second exposure, with a two-second embargo at each 15-minute end.
            early = zone_counts(frame.loc[(t >= 0) & (t < 898)])
            recent = zone_counts(frame.loc[(t >= 900) & (t < 1798)])
            future = zone_counts(frame.loc[(t >= 1800) & (t < 2700)])
            total_targets[int(order >= 199)] += sum(int(v.sum()) for v in future.values())
            active = lineups.loc[(lineups.start <= 30) & (lineups.sub_end > 30)
                                 & ~((lineups.card_period == 0) & (lineups.card_sec <= 1800))]
            on = set(zip(active.team_id, active.player_id))
            # Earlier players no longer active contribute to teammate context only.
            keys = sorted(on | {key for key in early.keys() | recent.keys() if key in roles})
            for key in keys:
                team, _ = key
                role = roles[key]
                league = normalize(role_totals[role] + 1)
                club = normalize(club_role_totals[team, role] + 60 * league)
                arrays["role"].append(club)
                arrays["pregame"].append(player_totals[key].copy())
                arrays["early"].append(early.get(key, zero))
                arrays["recent"].append(recent.get(key, zero))
                arrays["future"].append(future.get(key, zero) if key in on else zero)
                records.append((order, team, key in on))
        # No result from this match day enters its pregame model, including other games.
        for (team, player), role, count in day_updates:
            role_totals[role] += count
            club_role_totals[team, role] += count
            player_totals[team, player] += count
    meta = pd.DataFrame(records, columns=["order", "team", "active"])
    return meta, {key: np.stack(val) for key, val in arrays.items()}, total_targets


def main(actions, roster, output):
    meta, a, totals = panel(actions, roster)
    early, recent, target = a["early"], a["recent"], a["future"]
    pooled = early + recent
    tune = meta.order.to_numpy() < 199
    score = ~tune
    n_e, n_r = [v.sum(1, keepdims=True) for v in (early, recent)]
    def loss(p):
        return -(target * np.log(p)).sum(1)

    def choose(grid, predict):
        return min(grid, key=lambda v: loss(predict(v))[tune].sum())

    prior_b = choose([5, 20, 50, 100, 200], lambda b: normalize(a["pregame"] + b * a["role"]))
    pre = normalize(a["pregame"] + prior_b * a["role"])
    groups = meta.groupby(["order", "team"]).ngroup().to_numpy()
    def sum_peers(data):
        sums = np.zeros((groups.max() + 1, 9))
        np.add.at(sums, groups, data)
        return sums[groups] - data

    # Residual zone shift of recently active teammates after controlling their own pregame geography.
    peer_obs = sum_peers(recent)
    peer_exp = sum_peers(n_r * pre)
    ratio = np.ones_like(pre)
    valid = peer_obs.sum(1) > 0
    expected = normalize(peer_exp[valid])
    ratio[valid] = normalize(peer_obs[valid] + 25 * expected) / expected
    gamma = choose([0., 0.25, 0.5, 1.], lambda g: normalize(pre * ratio**g))
    base = normalize(pre * ratio**gamma)
    grid = [2, 5, 10, 20, 40, 80, 160, 320, 1000000]
    def posterior(counts, b):
        return normalize(counts + b * base)

    def side_marginal(p):
        # Zone is 3 * longitudinal_third + lateral_third, all in team orientation.
        return p.reshape(-1, 3, 3).sum(1)

    def with_side(p, side):
        return (p.reshape(-1, 3, 3) * (side / side_marginal(p))[:, None, :]).reshape(-1, 9)

    def side_from(counts, b):
        return side_marginal(posterior(counts, b))

    side_b = choose(grid, lambda b: with_side(base, side_from(pooled, b)))
    static_side = side_from(pooled, side_b)
    side_prior = with_side(base, static_side)
    models = {"pregame": pre, "pregame_team": base, "static_side": side_prior}
    options = {"pregame_shrinkage": prior_b, "teammate_shift_exponent": gamma,
               "static_side_shrinkage": side_b}
    for name, counts in (("early", early), ("recent", recent), ("pooled", pooled)):
        b = choose(grid, lambda s: posterior(counts, s))
        models[name] = posterior(counts, b)
        options[name + "_shrinkage"] = b

    # Score time order while preserving each player's total observed evidence mass.
    # w=0.5 recovers exactly the time-symmetric pooled baseline. Both directions are allowed.
    weights = [0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.75, 0.85]
    def weighted(w):
        raw = (1 - w) * early + w * recent
        mass = raw.sum(1, keepdims=True)
        return raw * np.divide(n_e + n_r, mass, out=np.zeros_like(mass), where=mass > 0)

    b9 = options["pooled_shrinkage"]
    w9 = choose(weights, lambda w: posterior(weighted(w), b9))
    models["ordered"] = posterior(weighted(w9), b9)
    options["recent_weight_full"] = w9
    # A stronger static-role control gives both forecasts identical pooled lane probabilities.
    depth_b = choose(grid, lambda b: with_side(posterior(pooled, b), static_side))
    depth_pooled = with_side(posterior(pooled, depth_b), static_side)
    wd = choose(weights, lambda w: with_side(posterior(weighted(w), depth_b), static_side))
    depth_ordered = with_side(posterior(weighted(wd), depth_b), static_side)
    ws = choose(weights, lambda w: with_side(depth_pooled, side_from(weighted(w), side_b)))
    models.update({"fixed_side_pooled_depth": depth_pooled, "fixed_side_ordered_depth": depth_ordered,
                   "ordered_side_pooled_depth": with_side(depth_pooled, side_from(weighted(ws), side_b))})
    options.update({"depth_shrinkage": depth_b, "recent_weight_depth": wd, "recent_weight_side": ws})
    np.testing.assert_allclose(side_marginal(depth_ordered), static_side)
    np.testing.assert_allclose(posterior(weighted(0.5), b9), models["pooled"])

    # Keep the same total evidence strength for the early vs late comparison for each player.
    equal_n = np.minimum(n_e, n_r)
    early_eq, recent_eq = [v * equal_n / np.maximum(n, 1) for v, n in ((early, n_e), (recent, n_r))]
    equal_b = min(grid, key=lambda b: (loss(posterior(early_eq, b)) + loss(posterior(recent_eq, b)))[tune].sum())
    options["equal_count_shrinkage"] = equal_b
    models.update({"equal_count_early": posterior(early_eq, equal_b),
                   "equal_count_recent": posterior(recent_eq, equal_b)})

    pairs = [("static_side", "pregame_team"), ("early", "pregame_team"), ("recent", "early"),
             ("pooled", "recent"), ("pooled", "early"), ("ordered", "pooled"),
             ("fixed_side_pooled_depth", "static_side"),
             ("fixed_side_ordered_depth", "fixed_side_pooled_depth"),
             ("ordered_side_pooled_depth", "fixed_side_pooled_depth"),
             ("equal_count_recent", "equal_count_early")]
    draws = np.random.default_rng(20261201).multinomial(67, np.full(67, 1 / 67), 10000)
    order = meta.order.to_numpy()
    n = target.sum(1)
    losses = {k: loss(p) for k, p in models.items()}
    result = {}
    for tag, mask in {"all": score, "both_windows_nonempty": score & (equal_n[:, 0] > 0)}.items():
        idx = order[mask] - 199
        def bymatch(values):
            return np.bincount(idx, weights=values[mask], minlength=67)
        counts = bymatch(n)
        assert np.all(counts > 0)
        gain = {}
        for new, old in pairs:
            d = bymatch(losses[old] - losses[new])
            intervals = np.quantile((draws @ d) / (draws @ counts), [0.025, 0.975])
            gain[new + "_over_" + old] = {"nll_drop": float(d.sum() / counts.sum()),
                                           "paired_match_95": intervals.tolist()}
        result[tag] = {"actions": int(counts.sum()), "players_with_target_per_match_summed": int((mask & (n > 0)).sum()),
                       "active_player_match_rows": int((mask & meta.active.to_numpy()).sum()),
                       "nll": {k: float(v[mask].sum() / counts.sum()) for k, v in losses.items()},
                       "paired_differences": gain}
    report = {"data": {"actions": str(actions), "roster": str(roster)}, "matches": {"warmup": 88, "tune": 111, "score": 67},
              "target": "At minute 30, predict a separate start-zone distribution for each then-active player, conditional on his acting during [1800,2700). Each observed action scores its actor's forecast; the actor is used only in scoring.",
              "history": "Same player's counts in [0,898) and [900,1798). Pregame data limited to earlier dates. Only broad static role from the roster is read; full-match fine role never enters.",
              "static_side": "Within-match, order-invariant 3-lane distribution from pooled prefix counts shrunk to pregame+teammates. This is observed on-ball lateral usage, not a measured tactical assignment.",
              "order_control": "Decay redistributes equal total observation mass across the windows. Weights and shrinkage picked on the middle 111 matches; 0.5 is time neutral. Separate lane and depth order tests use the same fixed complementary factor.",
              "coverage": {"tune_future_all": totals[0], "tune_future_on_known_roster": int(n[tune].sum()),
                           "score_future_all": totals[1], "score_future_on_known_roster": int(n[score].sum())},
              "settings": options, "results": result}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", required=True, type=Path)
    parser.add_argument("--roster", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.actions, args.roster, args.out)

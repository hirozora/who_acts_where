"""Build substitute forecasts with same-day-buffered Wyscout histories."""
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_zones import permitted_prefix


LEAGUES = ("England", "France", "Germany")
DECEMBER = {"England": 69, "France": 40, "Germany": 36}
EXPECTED = {"England": 209, "France": 190, "Germany": 153}
ZERO = np.zeros(9)


def normalized(x):
    return x / x.sum(axis=-1, keepdims=True)


def counts(z):
    return np.bincount(z, minlength=9).astype(float)


def js_divergence(p, q):
    middle = (p + q) / 2
    return ((p * np.log(p / middle)).sum() + (q * np.log(q / middle)).sum()) / 2


def entry_features(s, subs, starters, roles, cards, prior, events):
    minute, entrant, outgoing = s["minute"], s["playerIn"], s["playerOut"]
    cutoff = (minute + 1) * 60
    prefix = events[events.t < cutoff]
    same_minute = [v for v in subs if v["minute"] == minute]
    earlier = [v for v in subs if v["minute"] < minute]
    # Start-of-minute roster; all participants in this substitution batch are excluded.
    available = (starters | {v["playerIn"] for v in earlier}) - {v["playerOut"] for v in earlier}
    batch = {v[key] for v in same_minute for key in ("playerIn", "playerOut")}
    candidates = [i for i in available - batch if roles[i] == roles[outgoing]
                  and cards.get(i, np.inf) >= minute * 60]
    out = prior[outgoing]
    peer = min(candidates, key=lambda i: (js_divergence(prior[i], out), i)) if candidates else None

    def already_seen(player):
        return counts(prefix.loc[prefix.player_id == player, "zone"].to_numpy())

    return dict(own=prior[entrant], out=out, live=already_seen(outgoing), peer_id=peer,
                peer_pre=prior[peer] if peer is not None else None,
                peer_live=already_seen(peer) if peer is not None else None,
                batch_size=len(same_minute), same_role=roles[entrant] == roles[outgoing])


def check_snapshot(features, replay):
    for field, value in features.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, replay[field])
        else:
            assert value == replay[field], field


def build(release, league):
    manifest = json.loads((release / "configs/manifests" / f"{league}_model_train.json").read_text())
    fixtures = []
    for record in manifest:
        assert (record["league"], record["split"]) == (league, "model_train")
        date = datetime.fromtimestamp(record["kickoff"], timezone.utc).date().isoformat()
        if "2017-08-01" <= date < "2018-01-01":
            fixtures.append((date, record["match_id"]))
    fixtures.sort()
    ids = {match for day, match in fixtures}
    months = Counter(int(day[5:7]) for day, _ in fixtures)
    assert len(ids) == len(fixtures) == EXPECTED[league] and months[12] == DECEMBER[league]
    if league == "England":
        assert (months[8] + months[9], months[10], months[11]) == (67, 33, 40)

    extract = league + ("_train" if league == "England" else "_nontest")
    tables = release / "data/processed" / extract
    events = permitted_prefix(tables / "actions.parquet", ids,
                              ["team_id", "player_id", "actor_role", "period", "event_sec", "event_id", "zone"])
    lineups = permitted_prefix(tables / "onpitch.parquet", ids,
                               ["team_id", "player_id", "role", "card_period", "card_sec"])
    raw = json.loads((release / "data/raw/matches" / f"matches_{league}.json").read_text())
    formations = {m["wyId"]: {int(t): v["formation"] for t, v in m["teamsData"].items()}
                  for m in raw if m["wyId"] in ids}
    assert set(formations) == ids
    assert set(events.period) == {"1H", "2H"} and events.zone.between(0, 8).all()
    events["t"] = np.where(events.period == "2H", 2700 + events.event_sec, np.minimum(events.event_sec, 2700))
    events = events.sort_values(["match_id", "t", "event_id"], kind="stable")
    by_match = dict(tuple(events.groupby("match_id", sort=False)))
    rosters = dict(tuple(lineups.groupby(["match_id", "team_id"], sort=False)))
    personal, club, overall = [defaultdict(lambda: np.zeros(9)) for _ in range(3)]
    rows = []
    days = pd.DataFrame(fixtures, columns=["date", "match"]).groupby("date", sort=True)
    for day, daily in days:
        updates = []
        month = int(day[5:7])
        for match in daily.match:
            game = by_match[match]
            for (t, p, role), h in game.groupby(["team_id", "player_id", "actor_role"], sort=False):
                updates.append((t, p, role, counts(h.zone.to_numpy())))
            if month < (10 if league == "England" else 12):
                continue
            for team, formation in formations[match].items():
                subs = formation.get("substitutions")
                assert isinstance(subs, list) or subs == "null" or subs is None
                if not isinstance(subs, list):
                    continue
                starters = {p["playerId"] for p in formation["lineup"]}
                roster = rosters[match, team]
                roles = dict(zip(roster.player_id, roster.role))
                cards = {r.player_id: (r.card_sec if r.card_period == 0 else 2700 + r.card_sec)
                         for r in roster.itertuples() if r.card_period >= 0}
                prior = {}
                for p, role in roles.items():
                    role_prior = normalized(club[team, role] + 60 * normalized(overall[role] + 1))
                    prior[p] = normalized(personal[team, p] + 20 * role_prior)
                ev = game[game.team_id == team]
                for s in subs:
                    m, entrant, outgoing = s["minute"], s["playerIn"], s["playerOut"]
                    if not 46 <= m <= 85:
                        continue
                    t0 = (m + 1) * 60
                    feature = entry_features(s, subs, starters, roles, cards, prior, ev)
                    visible_subs = [v for v in subs if v["minute"] <= m]
                    visible_cards = {p: t for p, t in cards.items() if t < t0}
                    truncated = ev[(ev.t < t0) & (ev.player_id != entrant)]
                    check_snapshot(feature, entry_features(s, visible_subs, starters, roles,
                                                           visible_cards, prior, truncated))
                    future = ev[(ev.player_id == entrant) & (ev.t >= t0) & (ev.t < t0 + 900)]
                    rows.append(dict(league=league, date=day, match_id=match, team=team, minute=m,
                                     entrant=entrant, outgoing=outgoing, month=month, late=m > 74,
                                     beyond_last_action=t0 + 900 > game.t.max(), **feature,
                                     zones=future.zone.to_numpy(dtype=int)))
        for t, p, role, observation in updates:
            personal[t, p] += observation
            club[t, role] += observation
            overall[role] += observation
    return pd.DataFrame(rows), fixtures

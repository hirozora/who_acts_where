"""Export the specified contiguous prefix of the Wyscout model_train manifest."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_zones import permitted_prefix

NAMES = {"eng": "England", "fra": "France", "ger": "Germany", "ita": "Italy", "esp": "Spain"}
PASS = {"short_pass", "long_pass", "head_pass", "cross", "through_ball"}


def kickoff_flags(actions):
    """Conservative cross-provider pass rule, using only the current or earlier row."""
    group = [actions.match_id, actions.period]
    first = actions.groupby(group, sort=False).cumcount().eq(0)
    # Orient the score to the home team before comparing adjacent actors.
    assert set(actions.venue) <= {'home', 'away'}
    side = actions.venue.map({'home': 1, 'away': -1})
    home_diff = actions.score_diff * side
    conceded = (home_diff.groupby(group, sort=False).diff() * side).eq(-1)
    centre = actions.x.between(48, 52) & actions.y.between(48, 52)
    candidate = actions.action.isin(PASS) & centre
    half_start = first & actions.event_sec.between(0, 15)
    return candidate & half_start, candidate & conceded


def export(release, code, out):
    name = NAMES[code]
    held = code in {"ita", "esp"}
    until = "2018-03-01" if held else "2018-01-01"
    items = json.loads((release / "configs/manifests" / f"{name}_model_train.json").read_text())
    assert all((r["league"], r["split"]) == (name, "model_train") for r in items)
    fixtures = pd.DataFrame(
        [(r["match_id"], datetime.fromtimestamp(r["kickoff"], timezone.utc).date().isoformat())
         for r in items], columns=["match_id", "date"])
    fixtures = fixtures[fixtures.date < until].sort_values(["date", "match_id"])
    ids = set(fixtures.match_id)
    expected = dict(eng=69, fra=40, ger=36, ita=121, esp=127)[code]
    assert not fixtures.match_id.duplicated().any() and (fixtures.date >= "2017-12-01").sum() == expected
    path = release / "data/processed" / (name + ("_train" if code == "eng" else "_nontest"))
    a = permitted_prefix(path / "actions.parquet", ids, ["team_id", "player_id", "actor_role", "zone",
                          "period", "event_sec", "event_id", "action", "x", "y", "venue", "score_diff"])
    assert set(a.action) == PASS | {"touch", "shot", "take_on", "clearance", "carry"}
    assert a.zone.between(0, 8).all() and set(a.period) == {"1H", "2H"}
    a = a.rename(columns={"actor_role":"role", "zone":"z"})
    a["period"] = a.period.map({"1H":1, "2H":2})
    a["t"] = a.event_sec + (a.period - 1) * 2700
    a["position"] = None
    a = a.sort_values(["match_id","period","event_sec","event_id"], kind="stable")
    start_kick, after_goal = kickoff_flags(a)
    a["is_pass"] = a.action.isin(PASS) & ~(start_kick | after_goal)
    kicks = a.loc[start_kick | after_goal, ["match_id","event_id","period","event_sec","team_id",
                                            "x","y","action","score_diff","venue"]].copy()
    kicks["restart"] = np.where(start_kick.loc[kicks.index], "half_start", "after_conceding")
    a["seq"] = a.groupby("match_id", sort=False).cumcount() + 1
    h = a.groupby(["match_id","period"]).t.max().rename("end_t").reset_index()
    h["end_t"] = np.maximum(h.end_t, h.period * 2700)
    r = permitted_prefix(path / "onpitch.parquet", ids, ["team_id", "player_id", "role", "start", "sub_end",
                                                         "card_period", "card_sec"])
    r["start_t"] = np.where(r.start == 0, 0, (r.start + 1) * 60)
    card = np.where(r.card_period < 0, np.inf, r.card_sec + 2700 * r.card_period)
    r["end_t"] = np.minimum((r.sub_end + 1) * 60, card)
    raw = json.loads((release / "data/raw/matches" / f"matches_{name}.json").read_text())
    swaps = []
    for m in raw:
        if m["wyId"] not in ids:
            continue
        for team, info in m["teamsData"].items():
            lineup = info["formation"]
            changes = lineup.get("substitutions")
            if not isinstance(changes, list):
                assert changes in ("null", None)
                continue
            for change in changes:
                minute = int(change["minute"])
                swaps.append((m["wyId"], int(team), change["playerIn"], change["playerOut"],
                              (minute + 1)*60, minute, -1, 1 if minute < 45 else 2))
    sub = pd.DataFrame(swaps, columns="match_id team_id entrant outgoing t m seq period".split())
    pos = pd.DataFrame(columns="match_id team_id player_id t seq position source reason period".split())
    out.mkdir(parents=True, exist_ok=True)
    for stem, table in [("fixtures", fixtures), ("actions", a.drop(columns=["event_sec","event_id","action","x","y","score_diff","venue"])),
                        ("roster",r["match_id team_id player_id role start_t end_t".split()]),
                        ("positions",pos), ("halves",h), ("subs",sub), ("kickoff_audit",kicks)]:
        table.to_parquet(out / (stem+".parquet"), index=False)
    before_december = a[a.match_id.isin(fixtures.loc[fixtures.date < "2017-12-01", "match_id"]) & a.is_pass]
    direction_check = {"goalkeeper_mean_x_percent": float(before_december.loc[before_december.role == 'GK', 'x'].mean())}
    assert direction_check["goalkeeper_mean_x_percent"] < 33
    if code == 'eng':
        # The same two Arsenal players appear in the 2015/16 StatsBomb source.
        y = before_december.groupby('player_id').y.mean()
        direction_check.update(monreal_left_back_mean_y_percent=float(y[3560]), bellerin_right_back_mean_y_percent=float(y[167145]))
        assert y[3560] < y[167145]
    (out/"audit.json").write_text(json.dumps(dict(source=name, end_exclusive=until, fixtures=len(ids),
        evaluation_fixtures=expected, actions=len(a), passes=int(a.is_pass.sum()), substitutions=len(sub),
        kickoff_excluded_at_half=int(start_kick.sum()), kickoff_excluded_after_conceding=int(after_goal.sum()),
        kickoff_rule="first retained event in half at 0–15s, or first retained event after one goal conceded; five pass types originating at x,y in [48,52] percent. Other coded restart types are outside the five types. Untagged/offset restarts may remain.",
        pre_december_provider_coordinate_check=direction_check,
        roster_clock="substitution minute closes at (m+1)*60",half_end="last observed event or regulation"), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--league",required=True, choices=NAMES)
    p.add_argument("--release",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    export(args.release,args.league,args.out)

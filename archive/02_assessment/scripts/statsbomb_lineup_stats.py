"""Describe StatsBomb open-data line-up timelines for one competition-season.

Inputs are files downloaded beforehand from github.com/statsbomb/open-data:
  data/matches/<competition>/<season>.json  -> --matches
  data/lineups/<match_id>.json              -> one file per match in --lineups
Reports (1) start reasons of position spells, (2) player position changes caused by
Tactical Shift per match, (3) how often a starter's lateral side (from the position name:
Left* / Right* / otherwise centre) or exact position label differs from his most common one
over his earlier starts for the same team (players with at least 3 earlier starts).
"""
import argparse
import collections
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--matches", type=Path, required=True)
parser.add_argument("--lineups", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

matches = {m["match_id"]: m for m in json.loads(args.matches.read_text())}


def lane(position):
    if position.startswith("Left"):
        return "L"
    if position.startswith("Right"):
        return "R"
    return "C"


reasons = collections.Counter()
shifts_per_match = []
starters = []
shift_kind = collections.Counter()   # lane change of a player between consecutive spells
shift_first_half = 0
shift_moments_per_team_match = []
lane_changers_per_match = []
for mid in sorted(matches, key=lambda i: (matches[i]["match_date"], i)):
    teams = json.loads((args.lineups / f"{mid}.json").read_text())
    shifts = 0
    lane_changers = 0
    for team in teams:
        moments = set()
        for player in team["lineup"]:
            spells = player["positions"]
            for spell in spells:
                reasons[spell["start_reason"]] += 1
                shifts += spell["start_reason"] == "Tactical Shift"
            for prev, cur in zip(spells, spells[1:]):
                if cur["start_reason"] != "Tactical Shift":
                    continue
                moments.add((cur["from_period"], cur["from"]))
                a, b = lane(prev["position"]), lane(cur["position"])
                kind = "same_lane" if a == b else ("left_right_swap" if {a, b} == {"L", "R"} else "wide_centre")
                shift_kind[kind] += 1
                lane_changers += a != b
                shift_first_half += cur["from_period"] == 1
            first = [s for s in spells if s["start_reason"] == "Starting XI"]
            if first and first[0]["position"] != "Goalkeeper":
                pos = first[0]["position"]
                starters.append((matches[mid]["match_date"], mid, team["team_id"], player["player_id"], pos, lane(pos)))
        shift_moments_per_team_match.append(len(moments))
    shifts_per_match.append(shifts)
    lane_changers_per_match.append(lane_changers)

history = collections.defaultdict(collections.Counter)
compared = side_differs = label_differs = 0
for _, _, team, player, pos, side in sorted(starters):
    earlier = history[team, player]
    if sum(earlier.values()) >= 3:
        mode_pos, mode_side = earlier.most_common(1)[0][0]
        compared += 1
        side_differs += side != mode_side
        label_differs += pos != mode_pos
    earlier[pos, side] += 1

report = dict(
    note=__doc__,
    matches=len(matches),
    start_reasons=dict(reasons.most_common()),
    tactical_shift_position_changes_per_match=statistics.mean(shifts_per_match),
    share_matches_with_tactical_shift=sum(s > 0 for s in shifts_per_match) / len(shifts_per_match),
    starters_with_3_earlier_starts=compared,
    lateral_side_differs_from_earlier_mode=side_differs / compared,
    position_label_differs_from_earlier_mode=label_differs / compared,
    tactical_shift_changes_with_previous_spell=sum(shift_kind.values()),
    tactical_shift_change_kind_share={k: v / sum(shift_kind.values()) for k, v in shift_kind.items()},
    tactical_shift_share_first_half=shift_first_half / sum(shift_kind.values()),
    distinct_shift_moments_per_team_match=statistics.mean(shift_moments_per_team_match),
    share_team_matches_with_shift=sum(x > 0 for x in shift_moments_per_team_match) / len(shift_moments_per_team_match),
    lane_changing_players_per_match=statistics.mean(lane_changers_per_match),
    share_matches_with_lane_change=sum(x > 0 for x in lane_changers_per_match) / len(lane_changers_per_match),
    lane_rule="Lane from the position name: Left* -> L, Right* -> R, else C. Left/Right centre-backs and "
              "centre-midfielders therefore count as L/R although they mostly act near the centre lane.",
)
args.out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "note"}, indent=1))

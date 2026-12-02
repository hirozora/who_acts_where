"""Show the frozen forecasts for one team window of the study, next to what happened.

Run from the who_acts_where folder, for example:
  python3 tools/forecast.py --source wy --league ita --list 10
  python3 tools/forecast.py --source wy --league ita --match 2576263 --team 3158 --minute 30
  python3 tools/forecast.py --source sb --league eng --match 3754097 --team 39 --minute 60 --models M1 M5 --csv out.csv

Inputs are explicit: study/data/<source>_<league>/panel.npz (the prepared windows) and the frozen
fit study/models/core_<wys|sb>.json. Forecasts come from study/core.py predict(), unchanged.
Player names come from the Wyscout release's players.json or, for StatsBomb, from the Starting XI
and Substitution events of the match in study/raw/<revision>/<league>/events/<match>.json.gz.

Zones are in the team's attacking direction: z = 3 * depth + lane, depth 0 = own third,
1 = middle third, 2 = attacking third; lane 0 = left, 1 = centre, 2 = right.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
sys.path.insert(0, str(STUDY))
import core  # noqa: E402
from data_pipeline import REV, RAW  # noqa: E402

ROLE = {0: "UNK", 1: "GK", 2: "DF", 3: "MD", 4: "FW"}
DEPTH = ("own", "mid", "att")
LANE = ("L", "C", "R")


def unescape(name):
    """The public Wyscout players.json stores non-ASCII names as literal \\uXXXX sequences."""
    return json.loads(f'"{name}"') if "\\u" in name else name


def player_names(source, league, match_id):
    if source == "wy":
        return {p["wyId"]: unescape(p["shortName"])
                for p in json.loads((RAW / "entities" / "players.json").read_text())}
    path = STUDY / "raw" / REV / league / "events" / f"{match_id}.json.gz"
    with gzip.open(path, "rt") as fh:
        events = json.load(fh)
    names = {}
    for e in events:
        if e["type"]["name"] in ("Starting XI", "Tactical Shift"):
            for row in e["tactics"]["lineup"]:
                names[row["player"]["id"]] = row["player"]["name"]
        if e["type"]["name"] == "Substitution":
            names[e["player"]["id"]] = e["player"]["name"]
            names[e["substitution"]["replacement"]["id"]] = e["substitution"]["replacement"]["name"]
    return names


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--source", choices=["wy", "sb"], required=True)
    cli.add_argument("--league", choices=["eng", "fra", "ger", "ita", "esp"], required=True)
    cli.add_argument("--list", type=int, help="print the first N windows and exit")
    cli.add_argument("--match", type=int)
    cli.add_argument("--team", type=int)
    cli.add_argument("--minute", type=int, choices=[15, 30, 60, 75])
    cli.add_argument("--models", nargs="+", default=["M1", "M5"], choices=list(core.MODEL_NAMES))
    cli.add_argument("--csv", type=Path, help="also write the full player x zone tables here")
    args = cli.parse_args()

    panel = core.load_panel(core.folder(args.source, args.league) / "panel.npz")
    if args.list:
        for i in range(min(args.list, len(panel["match_id"]))):
            print(panel["date"][i], panel["split"][i], "match", panel["match_id"][i],
                  "team", panel["team_id"][i], "minute", panel["minute"][i])
        return
    if args.match is None or args.team is None or args.minute is None:
        cli.error("--match, --team and --minute are required unless --list is given")
    hit = np.flatnonzero((panel["match_id"] == args.match) & (panel["team_id"] == args.team)
                         & (panel["minute"] == args.minute))
    if len(hit) != 1:
        raise SystemExit(f"expected exactly one window, found {len(hit)}; use --list to see windows")
    window = core.take(panel, hit)
    forecasts = core.predict(window, core.config("wys" if args.source == "wy" else "sb"), only=args.models)

    names = player_names(args.source, args.league, args.match)
    players, roles, active = window["players"][0], window["roles"][0], window["active"][0]
    actual = window["y"][0].astype(float)
    total = actual.sum()
    print(f"{args.source} {args.league} match {args.match} ({window['date'][0]}, {window['split'][0]}), "
          f"team {args.team}, forecast at minute {args.minute} for the next 15 minutes; "
          f"{int(total)} actual actions")
    rows = []
    for model, table in forecasts.items():
        table = table[0]
        loss = -(actual * np.log(np.maximum(table, 1e-100))).sum() / total if total else float("nan")
        print(f"\n== {model}: joint NLL on this window {loss:.4f} nats per action")
        print(f"{'player':28s} {'role':4s} {'share':>6s} {'actual':>6s} | lane L/C/R          | third own/mid/att")
        for slot in range(len(players)):
            if not active[slot]:
                continue
            share = table[slot].sum()
            grid = (table[slot] / share).reshape(3, 3)
            label = "OTHER (not yet named)" if players[slot] == -1 else f"{names.get(int(players[slot]), '?')} ({players[slot]})"
            print(f"{label[:28]:28s} {ROLE[int(roles[slot])]:4s} {share:6.1%} {int(actual[slot].sum()):6d} | "
                  + " ".join(f"{v:5.1%}" for v in grid.sum(0)) + " | "
                  + " ".join(f"{v:5.1%}" for v in grid.sum(1)))
            for z in range(9):
                rows.append((model, int(players[slot]), names.get(int(players[slot]), ""), ROLE[int(roles[slot])],
                             z, DEPTH[z // 3], LANE[z % 3], float(table[slot, z]), int(actual[slot, z])))
        named = [(table[s, z], s, z) for s in range(len(players)) if active[s] and players[s] != -1 for z in (6, 7, 8)]
        print("attacking-third watch list (top five named player x zone cells):")
        for prob, s, z in sorted(named, reverse=True)[:5]:
            print(f"   {names.get(int(players[s]), '?')[:24]:24s} {DEPTH[z // 3]}-{LANE[z % 3]}  "
                  f"p={prob:.3f}  actual={int(actual[s, z])}")
    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["model", "player_id", "name", "role", "zone", "third", "lane", "probability", "actual"])
            out.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()

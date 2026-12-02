"""Freeze both player and team-zone marginals and isolate the predicted assignment of names to zones."""
import argparse
import json
from pathlib import Path

import numpy as np

from team_region_demand import forecast_table, metrics, norm, panel, top5_credit
from window_axis_shrinkage import joint_z, two_marginal_z


def scale_to_gate(seed, gate):
    # All active named cells are positive, and OTHER has exactly the same nine cells throughout.
    named = seed[:, :-1].copy()
    original = named.copy()
    row = gate[:, :-1].sum(2, keepdims=True)
    col = gate[:, :-1].sum(1, keepdims=True)
    real = row[:, :, 0] > 0
    assert np.all(named[real] > 0) and not named[~real].any()
    for step in range(1, 2001):
        named *= col / named.sum(1, keepdims=True)
        named *= np.divide(row, named.sum(2, keepdims=True), out=np.ones_like(row), where=row>0)
        if abs(named.sum(1, keepdims=True)-col).max() < 1e-13:
            break
    else:
        raise RuntimeError("IPF did not converge")
    pred = np.concatenate([named, gate[:, -1:]], axis=1)
    assert np.all(pred[:, :-1][real] > 0)
    # Row and column scaling keeps all 2x2 log odds ratios of the seed.
    odds_error = 0.
    for a, b, active in zip(named, original, real):
        ratio = np.log(a[active] / b[active])
        odds_error = max(odds_error, float(abs(np.diff(np.diff(ratio, axis=0), axis=1)).max()))
    check = {"iterations": step, "max_row_marginal_absolute_error": float(abs(pred.sum(2)-gate.sum(2)).max()),
             "max_column_marginal_absolute_error": float(abs(pred.sum(1)-gate.sum(1)).max()),
             "max_other_cell_absolute_error": float(abs(pred[:,-1]-gate[:,-1]).max()),
             "max_adjacent_named_log_odds_ratio_error": odds_error}
    assert max(check[k] for k in check if k != "iterations") < 1e-11
    return pred, check


def run(args):
    reference = json.loads(args.joint.read_text())
    cfg = json.loads(args.axis.read_text())["choices"]
    q, tables, outcomes, _ = forecast_table(args.data, {"gate": args.gate}, reference)
    gate = tables["gate"]
    meta, a, _ = panel(args.data)
    active = meta.active.to_numpy()
    rows = meta[active]
    keys = ["game", "team", "cut"]
    group = rows.groupby(keys, sort=True).ngroup().to_numpy()
    slot = rows.groupby(keys, sort=True).cumcount().to_numpy()
    np.testing.assert_array_equal(rows[keys].to_numpy(), q[keys].to_numpy()[group])
    p = norm(a["entire"][active] + 20*a["role"][active])
    seen = a["hist"][active]
    fix = cfg["lane_first"]
    tm = cfg["two_marginal"]
    seeds = {"pregame": p, "fixed_lane_depth": joint_z(p, seen, fix["marginal"], fix["within"], "lane"),
             "two_marginal": two_marginal_z(p, seen, tm["lane"], tm["depth"])}
    held = q.order.ge(199).to_numpy()
    count = outcomes[held]
    g = gate[held]
    joint = {"gate": g}
    checks = {}
    raw = {}
    for name, conditional in seeds.items():
        seed = gate.copy()
        seed[group, slot] = conditional * gate[group, slot].sum(1, keepdims=True)
        raw[name] = seed[held]
        joint[name], checks[name] = scale_to_gate(seed[held], g)
    replay, checks["gate"] = scale_to_gate(g, g)
    checks["gate"]["max_cell_self_reconstruction_error"] = float(abs(replay-g).max())
    assert checks["gate"]["max_cell_self_reconstruction_error"] < 1e-13
    # As an anchor-sensitivity check, make the live model match the pregame
    # column margin instead. The actor probabilities and OTHER region table agree.
    joint["gate_at_pregame_columns"], checks["gate_at_pregame_columns"] = scale_to_gate(g, raw["pregame"])
    match, idx = np.unique(q.game[held], return_inverse=True)
    assert len(match) == 67 and len(idx) == 268
    n = np.bincount(idx, weights=count.sum((1,2)))
    attack = np.bincount(idx, weights=count[:,:,6:].sum((1,2)))
    assert n.sum() == 24231 and attack.sum() == 6876
    boot = np.random.default_rng(19122026).multinomial(len(n), np.full(len(n), 1/len(n)), 5000)
    fields = ["joint_nll", "team_zone_nll", "actor_nll", "attacking_third_top5", "all_pitch_top5"]
    denominators = np.stack([n,n,n,attack,n], axis=1)
    sums = {}
    for name, pred in {**joint, **{"raw_" + k: v for k,v in raw.items()}}.items():
        stats = metrics(pred, count)
        top = [top5_credit(table) @ y.ravel() for table,y in zip(pred,count)]
        stats = np.column_stack([stats, top])
        sums[name] = np.stack([np.bincount(idx, weights=v) for v in stats.T], axis=1)
    scores = {name: dict(zip(fields,(s.sum(0)/denominators.sum(0)).tolist())) for name,s in sums.items()}
    pairs = {}
    for new,old in (("gate","pregame"), ("fixed_lane_depth","pregame"), ("two_marginal","pregame"),
                    ("gate","fixed_lane_depth"), ("gate","two_marginal"), ("gate","raw_pregame"),
                    ("gate_at_pregame_columns","raw_pregame")):
        gain = sums[new] - sums[old]
        gain[:,:3] *= -1
        limits = np.quantile((boot @ gain)/(boot @ denominators), [.025,.975], axis=0)
        pairs[new + "_over_" + old] = {name: {"gain": float(val), "pair95": [float(lo),float(hi)]}
                 for name,val,lo,hi in zip(fields, gain.sum(0)/denominators.sum(0), *limits)}
    out = {"inputs": {k: str(v) for k,v in vars(args).items() if k!="out"},
           "protocol": "England_train, previously evaluated 67 matches. Every table has the same forecast actor margin. Starting from positive named-player cell probabilities, IPF sets the named column margin to that of the 19-parameter live gate in each team-window. OTHER's nine cells are copied unchanged, so the full team zone margins are also identical. All target margins come from the gate forecast; future counts only score predictions. Raw tables omit this IPF step.",
           "models": {"pregame": "Player's accumulated 9-zone history, shrunk by 20 to the team/role prior, then projected.",
                      "gate_at_pregame_columns": "Reverse anchor sensitivity. Give the live gate the raw pregame model's zone marginal and compare to raw_pregame; both use the same actor rates.",
                      "fixed_lane_depth": fix, "two_marginal": tm, "gate": "Reference live 19-coefficient lane gate, K_depth=64. No parameters selected in this replay."},
           "sample": {"matches": len(match), "team_windows": len(idx), "actions": int(n.sum()),
                      "attacking_third_actions": int(attack.sum()), "other_actions": int(count[:, -1].sum())},
           "checks": checks, "scores": scores, "paired_gains": pairs,
           "uncertainty": "5,000 paired game-level percentile bootstrap draws. Top-5 values are fractions. Attacking-third coverage selects five named pairs; its denominator also counts OTHER. All-pitch coverage can select OTHER-region."}
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "gate", "joint", "axis", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    run(ap.parse_args())

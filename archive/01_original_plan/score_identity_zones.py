"""Replay two existing player-zone forecasts on the English main-view development set."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from build import GROUPS
from formal_data import SEEDS
from structured_model import INPUTS
from train_spatial import dataset
from train_structured_dev import load_net


FIRST, END = 266, 323
N_GAMES = END - FIRST
METRICS = ("actor_nll", "zone_nll", "zone_given_role_nll", "zone_given_actor_nll",
           "role_gain", "identity_within_role_gain", "actor_and_zone_nll")


def losses(q, batch):
    # Both models use the common support of players on the query roster.
    q = q.double()
    q = q / q.sum((1, 2), keepdim=True)
    player_mass = q.sum(2)
    valid = batch["roster"] > 0
    groups = batch["group"]
    same_role = (groups[:, :, None] == groups[:, None, :]) & valid[:, None, :]
    pooled = same_role.double() @ q
    pooled = pooled / pooled.sum(2, keepdim=True).clamp_min(1.e-30)
    role_only = player_mass[:, :, None] * pooled
    torch.testing.assert_close(role_only.sum(2), player_mass)
    torch.testing.assert_close(role_only.sum(1), q.sum(1))
    row = torch.arange(len(q))
    actor, zone = batch["slot"], batch["zone"]
    assert valid[row, actor].all()
    lp_i = player_mass[row, actor].log()
    lp_z = q.sum(1)[row, zone].log()
    lp_zr = pooled[row, actor, zone].log()
    lp_iz = q[row, actor, zone].log()
    lp_zi = lp_iz - lp_i
    scores = torch.stack((-lp_i, -lp_z, -lp_zr, -lp_zi, lp_zr-lp_z, lp_zi-lp_zr, -lp_iz), 1)
    assert scores.isfinite().all()
    comparable = (same_role[row, actor].sum(1) > 1) & (groups[row, actor] < len(GROUPS))
    return scores.numpy(), comparable.numpy()


@torch.inference_mode()
def replay(args, seed):
    settings = SimpleNamespace(formal=args.formal, events=args.events, view="main", seed=seed, device="cpu")
    games = dataset(settings, FIRST, END)
    scored = games.data["action"] >= 0
    use = scored & (games.data["zone"] >= 0) & (games.data["slot"] >= 0)
    assert int(scored.sum()) == 61803 and int(use.sum()) == 61120
    folder = args.fine / "main" / f"team_joint_{seed}"
    recipe = json.loads((folder / "selection.json").read_text())
    model = load_net("team_joint", folder / "refit" / f"r{recipe['recipe']}_e{recipe['epoch']}.pt",
                     "cpu", spatial=True)
    upstream = args.formal / "runs/equal/main" / f"upstream_{seed}"
    with np.load(folder / "dev_top1.npz") as archived:
        for key in ("sec", "target_id", "action", "period", "team"):
            np.testing.assert_array_equal(archived[key], games.data[key][scored])
        np.testing.assert_array_equal(archived["match"], games.match[scored])
        raw = archived["raw"]
    forecast_row = np.cumsum(scored) - 1
    totals = np.zeros((2, 2, N_GAMES, len(METRICS)), dtype=np.float64)
    counts = np.zeros((2, N_GAMES), dtype=np.int64)
    for j in range(N_GAMES):
        lo, hi = games.offsets[j:j+2]
        with np.load(upstream / f"{j+FIRST:03}.npz") as cached:
            for key in ("target_id", "sec"):
                np.testing.assert_array_equal(cached[key], games.data[key][lo:hi])
            reference = (cached["pi"][:, :, None, None] * cached["joint"]).sum(1)
        local = np.flatnonzero(use[lo:hi])
        for start in range(0, len(local), 128):
            ix = local[start:start+128]
            rows = ix + lo
            batch = games.batch(rows)
            logits, (_, weights, _, _, _) = model({k: batch[k] for k in (*INPUTS, "offset")})
            np.testing.assert_allclose(logits.numpy(), raw[forecast_row[rows]], atol=2.e-5, rtol=1.e-5)
            # The twelfth slot in Structured is an explicit outside-roster outcome.
            for m, q in enumerate((torch.from_numpy(reference[ix]), weights.sum(1)[:, :11])):
                values, multi = losses(q, batch)
                totals[m, 0, j] += values.sum(0)
                totals[m, 1, j] += values[multi].sum(0)
                if m == 0:
                    counts[:, j] += (len(ix), multi.sum())
    return totals, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("formal", "fine", "events", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    runs = []
    for seed in SEEDS:
        totals, counts = replay(args, seed)
        if runs:
            np.testing.assert_array_equal(counts, base_counts)
        base_counts = counts
        runs.append(totals)
        print("replayed", seed, flush=True)
    boot = np.random.default_rng(20260715).multinomial(N_GAMES, np.full(N_GAMES, 1/N_GAMES), 10000)
    all_totals = np.mean(runs, axis=0)
    output = {"seeds": list(SEEDS), "matches": N_GAMES, "split": "equal/main, English development"}
    for group, name in enumerate(("all", "known_role_with_teammate")):
        c = base_counts[group]
        aggregated = all_totals[:, group]
        means = aggregated.sum(1) / c.sum()
        contrasts = np.stack((aggregated[0], aggregated[1], aggregated[1]-aggregated[0]))
        intervals = np.quantile((boot @ contrasts) / (boot @ c)[None, :, None], [.025,.975], axis=1)
        output[name] = {"queries": int(c.sum())}
        for k, label in enumerate(("seq_person", "fine_joint", "fine_minus_seq")):
            point = means[k] if k < 2 else means[1]-means[0]
            output[name][label] = {metric: [float(point[i]), *intervals[:, k, i].tolist()]
                                    for i, metric in enumerate(METRICS)}
    with args.out.open("x") as dest:
        json.dump(output, dest, indent=2)
        dest.write("\n")


if __name__ == "__main__":
    main()

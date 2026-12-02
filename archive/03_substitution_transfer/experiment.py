"""Run the pre-specified calendar-frozen replacement study on the three 2017 extracts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import PREFIXES, arrays, blend, check_nesting, fit, loss, predictions, update
from panel import DECEMBER, LEAGUES, build, counts


PAIRS = (("B", "A"), ("C", "B"), ("D", "B"), ("D", "C"))
SEED = 20261202


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def reproduce(assessment, league, frame):
    archive = json.loads((assessment / f"sub_pilot_{league.lower()}.json").read_text())
    x = arrays(frame)
    cfg = archive["settings"]
    w = np.where(x["same"], cfg["w_same_role"], cfg["w_diff_role"])[:, None]
    out = update(x["out"], x["live"], cfg["out_live_k"])
    pred = dict(own=x["own"], out_pre=x["out"], out_live=out, mix=blend(x["own"], out, w))
    y = x["labels"]
    n = int(y.sum())
    contributing = int((y.sum(1) > 0).sum())
    assert (contributing, n) == (archive["all"]["subs"], archive["all"]["actions"])
    for key, p in pred.items():
        np.testing.assert_allclose(loss(p, y).sum()/n, archive["all"]["nll"][key], atol=1e-12, rtol=0.)
    return dict(positive_substitutions=contributing, actions=n, reproduced_models=list(pred))


def top3(p, y):
    cut = np.partition(p, -3, axis=1)[:, -3, None]
    above, ties = p > cut, p == cut
    credits = above + ties * (3 - above.sum(1, keepdims=True)) / ties.sum(1, keepdims=True)
    return (credits * y).sum(axis=1)


def pack(point, replicates):
    valid = replicates[np.isfinite(replicates)]
    if len(valid) == 0:
        raise ValueError("No supported bootstrap samples")
    return dict(value=float(point), ci95=np.quantile(valid, [.025, .975]).tolist(),
                valid_draws=len(valid))


def score_country(league, frame, fixtures, cfg, boot, records):
    x = arrays(frame)
    point = predictions(x, cfg)
    matched = frame.peer_id.notna().to_numpy()
    fake = predictions(arrays(frame[matched]), cfg, peer=True)
    for m in ("C", "D"):
        p = np.full_like(point[m], np.nan)
        p[matched] = fake[m]
        point["peer_" + m] = p
    index = {match: i for i, (day, match) in enumerate(fixtures)}
    gidx = frame.match_id.map(index).to_numpy()
    lens = x["labels"].sum(axis=1)
    groups = dict(all=np.ones(len(frame), dtype=bool), matched=matched,
                  same_role=x["same"], different_role=~x["same"],
                  single=frame.batch_size.eq(1).to_numpy(), multiple=frame.batch_size.gt(1).to_numpy(),
                  minutes_46_74=~frame.late.to_numpy(), minutes_75_85=frame.late.to_numpy())
    result, resamples = {}, {}
    for prefix in PREFIXES:
        seen = np.stack([counts(z[:prefix]) for z in frame.zones])
        y = x["labels"] - seen
        ps = {k: update(p, seen, cfg["entrant_strength"]) if prefix else p for k, p in point.items()}
        for group, membership in groups.items():
            eligible = membership & (lens >= prefix)
            ids = gidx[eligible]
            actual = y[eligible]
            def by_game(v):
                return np.bincount(ids, weights=v, minlength=len(fixtures))
            n = by_game(actual.sum(1))
            if n.sum() == 0:
                raise ValueError(f"Empty scoring group {league} {prefix} {group}")
            sample = dict(eligible=int(eligible.sum()), positive=int((actual.sum(1)>0).sum()),
                          actions=int(n.sum()), matches_with_actions=int((n>0).sum()))
            totals, metrics = {}, {}
            models = list("ABCD") + (["peer_C", "peer_D"] if group == "matched" else [])
            for m in models:
                p = ps[m][eligible]
                np.testing.assert_allclose(p.sum(1), 1., rtol=0, atol=3e-15)
                totals[m] = np.stack([by_game(loss(p, actual)), by_game(top3(p, actual))], axis=1)
                avg = totals[m].sum(axis=0)/n.sum()
                metrics[m] = dict(nll=float(avg[0]), top3=float(avg[1]))
                for (day, game), num, (nl, hits) in zip(fixtures, n, totals[m]):
                    records.append((league, day, game, prefix, group, m, int(num), nl, hits))
            comparisons = {}
            pairs = list(PAIRS)
            if group == "matched":
                pairs.extend([("C", "peer_C"), ("D", "peer_D")])
            boot_n = boot @ n
            for new, old in pairs:
                diff = (totals[new] - totals[old]) * [-1., 1.]
                delta = diff.sum(0)/n.sum()
                with np.errstate(invalid="ignore", divide="ignore"):
                    reps = (boot @ diff)/boot_n[:, None]
                name = new + "_over_" + old
                comparisons[name] = {k: pack(delta[i], reps[:, i]) for i,k in enumerate(("nll", "top3"))}
                if group in ("all", "matched"):
                    resamples[prefix, group, name] = (delta, reps)
            result[f"{prefix}_{group}"] = dict(sample=sample, scores=metrics, gains=comparisons)
    return result, resamples


def run(release, assessment, out):
    frames, fixtures = {}, {}
    for league in LEAGUES:
        print(f"Build and audit {league}", flush=True)
        frames[league], fixtures[league] = build(release, league)
    training = frames["England"].query("month < 12")
    dec = {l: f.query("month == 12").reset_index(drop=True) for l,f in frames.items()}
    tests = {l: [(d,g) for d,g in f if d.startswith("2017-12")] for l,f in fixtures.items()}
    audits = {l: reproduce(assessment, l, dec[l]) for l in ("France","Germany")}
    print(f"Original French/German denominators and all four archived NLLs verified: {audits}", flush=True)
    frozen = fit(training)
    cfg = frozen["parameters"]
    for f in dec.values():
        check_nesting(arrays(f), cfg)
    dump(out/"frozen.json", frozen)
    print(f"Frozen before December scoring: {cfg}", flush=True)
    records, summary, samples, resamples = [], {}, {}, {}
    for draw, league in zip(np.random.SeedSequence(SEED).spawn(3), LEAGUES):
        f = dec[league]
        num = len(tests[league])
        assert num == DECEMBER[league]
        rng = np.random.default_rng(draw)
        boot = rng.multinomial(num, np.full(num,1/num), size=5000)
        summary[league], resamples[league] = score_country(league, f, tests[league], cfg, boot, records)
        samples[league] = dict(fixtures=num, substitutions=len(f), with_action=int(f.zones.map(len).gt(0).sum()),
                               matched=int(f.peer_id.notna().sum()), multiple=int(f.batch_size.gt(1).sum()),
                               past_90=int(f.late.sum()), past_last_record=int(f.beyond_last_action.sum()))
    pooled = {}
    for key,(pf,rf) in resamples["France"].items():
        pg,rg = resamples["Germany"][key]
        effect, reps = (pf+pg)/2, (rf+rg)/2
        prefix, group, name = key
        pooled.setdefault(f"{prefix}_{group}", {})[name] = {
            k: pack(effect[i],reps[:,i]) for i,k in enumerate(("nll","top3"))}
    pd.DataFrame(records,columns=["league","date","match_id","entrant_actions_seen","group","model",
                                  "actions","sum_nll","top3_hits"]).to_csv(out/"per_match.csv",index=False)
    subs = pd.concat(dec.values(),ignore_index=True).copy()
    subs["actions"] = subs.zones.map(len)
    cols = ["league","date","match_id","team","minute","entrant","outgoing","peer_id","same_role","batch_size",
            "late","beyond_last_action","actions"]
    subs[cols].to_csv(out/"substitutions.csv",index=False)
    dump(out/"metrics.json", dict(seed=SEED, legacy_audit=audits, sample=samples,
                                  results=summary, france_germany_equal_weight=pooled))
    print("Wrote per-match sufficient statistics and paired intervals.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("release","assessment","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    run(args.release,args.assessment,args.out)

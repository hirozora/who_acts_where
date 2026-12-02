"""Fit four positive categorical forecasts using only their designated calendar blocks."""
import numpy as np

from panel import counts, normalized


# None encodes the infinite prior strength exactly in JSON.
STRENGTHS = (None, 320, 160, 80, 40, 20, 10, 5, 2)
WEIGHTS = np.arange(20, -1, -1) / 20
EXPONENTS = (0., .25, .5, .75, 1.)
PREFIXES = (0, 1, 3, 5)


def arrays(frame):
    values = {s: np.stack(frame[s]) for s in ("own", "out", "live")}
    for s in ("peer_pre", "peer_live"):
        values[s] = np.stack([x if x is not None else np.full(9, np.nan) for x in frame[s]])
    values["same"] = frame.same_role.to_numpy()
    values["labels"] = np.stack([counts(z) for z in frame.zones])
    return values


def update(prior, seen, strength):
    return prior if strength is None else normalized(strength * prior + seen)


def loss(probability, y):
    return -(y * np.log(probability)).sum(axis=1)


def grouped_fit(x, prediction, grid):
    parameters = {}
    for same, label in ((True, "same"), (False, "different")):
        mask = x["same"] == same
        assert x["labels"][mask].sum() > 0
        parameters[label] = float(min(grid, key=lambda v: loss(prediction(v)[mask], x["labels"][mask]).sum()))
    return parameters


def role_values(x, parameters):
    return np.where(x["same"], parameters["same"], parameters["different"])[:, None]


def blend(own, out, w):
    return w * own + (1 - w) * out


def transfer(base, ratio, exponent):
    return normalized(base * ratio ** exponent)


def fit_mix(x, strength):
    out = update(x["out"], x["live"], strength)
    return grouped_fit(x, lambda w: blend(x["own"], out, w), WEIGHTS)


def static(x, b):
    return blend(x["own"], x["out"], role_values(x, b))


def fit_d(x, b, strength):
    ratio = update(x["out"], x["live"], strength) / x["out"]
    return grouped_fit(x, lambda e: transfer(static(x, b), ratio, e), EXPONENTS)


def predictions(x, cfg, *, peer=False):
    base = static(x, cfg["B"])
    def ratio(k):
        if peer:
            return update(x["peer_pre"], x["peer_live"], k) / x["peer_pre"]
        return update(x["out"], x["live"], k) / x["out"]
    cprior = normalized(x["out"] * ratio(cfg["C_strength"]))
    c = blend(x["own"], cprior, role_values(x, cfg["C"]))
    d = transfer(base, ratio(cfg["D_strength"]), role_values(x, cfg["D"]))
    return {"A": x["own"], "B": base, "C": c, "D": d}


def fit(frame):
    train = arrays(frame[frame.month == 10])
    valid_frame = frame[frame.month == 11]
    val = arrays(valid_frame)
    combined = arrays(frame)
    assert set(frame.month) == {10, 11} and set(frame.league) == {"England"}
    b = fit_mix(train, None)
    trials = []
    for strength in STRENGTHS:
        cfg = dict(B=b, C_strength=strength, D_strength=strength,
                   C=fit_mix(train, strength), D=fit_d(train, b, strength))
        preds = predictions(val, cfg)
        trials.append(dict(strength=strength, **{m: float(loss(preds[m], val["labels"]).sum() / val["labels"].sum())
                                                  for m in ("C", "D")}))
    ck = min(trials, key=lambda v: v["C"])["strength"]
    dk = min(trials, key=lambda v: v["D"])["strength"]
    b = fit_mix(combined, None)
    cfg = dict(B=b, C=fit_mix(combined, ck), C_strength=ck, D=fit_d(combined, b, dk), D_strength=dk)
    prefix_trials = []
    for k in STRENGTHS:
        total, n = 0., 0
        for t in PREFIXES[1:]:
            past = np.stack([counts(z[:t]) for z in valid_frame.zones])
            future = val["labels"] - past
            total += loss(update(val["own"], past, k), future).sum()
            n += future.sum()
        prefix_trials.append(dict(strength=k, nll=float(total / n)))
    cfg["entrant_strength"] = min(prefix_trials, key=lambda v: v["nll"])["strength"]
    return dict(parameters=cfg, november_trials=trials, entrant_trials=prefix_trials,
                fitted_matches=int(frame.match_id.nunique()), fitted_substitutions=len(frame),
                fitted_actions=int(combined["labels"].sum()), latest_date=max(frame.date))


def check_nesting(x, cfg):
    nested = dict(cfg, C_strength=None, C=cfg["B"], D={"same": 0., "different": 0.})
    pred = predictions(x, nested)
    for m in ("C", "D"):
        np.testing.assert_allclose(pred[m], pred["B"], rtol=0., atol=2e-15)
    for p in predictions(x, cfg).values():
        assert np.all(p > 0)
        np.testing.assert_allclose(p.sum(axis=1), 1., rtol=0., atol=2e-15)

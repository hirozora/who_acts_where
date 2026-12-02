"""R1 through R3. The entrant's pregame profile is a mixture component in every fit."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from transition_data import EPS, LAG, counts, norm

KS = (0, 1, 3, 5)
CAP = 13
LEFT = {5, 6, 8, 11, 15, 16, 20, 21, 24}
RIGHT = {2, 3, 7, 9, 12, 13, 17, 18, 22}


def side(pos):
    if pos in LEFT:
        return -1
    if pos in RIGHT:
        return 1
    return 0


def role_group(a, b):
    if a not in {"GK", "DF", "MD", "FW"} or b not in {"GK", "DF", "MD", "FW"}:
        return "unknown"
    return "same" if a == b else "different"


def sub_records(g, profile, league):
    rows = []
    for s in g.subs.itertuples():
        t, p, out = s.team_id, s.entrant, s.outgoing
        if min(p,out) <= 0:
            # Provider recorded a change but its replacement edge lacks a named endpoint.
            continue
        q = s.t + LAG + EPS
        end = q + 900.
        role = g.roles.get((t, p), "UNK")
        out_role = g.roles.get((t, out), "UNK")
        group = role_group(role, out_role)
        own = profile.player(t, p, role)
        donors = [out] + [a for a in g.active(t, s.t) if a not in (p, out)]
        if len(donors) > CAP:
            raise ValueError(f"More than {CAP} candidates in match {g.fx.match_id}")
        n = len(donors)
        donor_pre = np.zeros((CAP, 9))
        donor_hist = np.zeros((CAP, 9))
        att = np.zeros((CAP, 6))
        for j, a in enumerate(donors):
            r = g.roles.get((t, a), "UNK")
            pre = profile.player(t, a, r)
            hist = g.hist(t, a, q)
            donor_pre[j], donor_hist[j] = pre, hist
            # scaled Hellinger affinity, prior role agreement, explicit replacement edge
            att[j] = [j == 0, role_group(role, r) == "same", np.sqrt(own * pre).sum(),
                      np.log1p(hist.sum()) / 4., bool(g.position(t, a, q - LAG)), r == "GK"]
        # Pad the denominator safely: masking guarantees zero attention to these slots.
        donor_pre[n:] = 1 / 9.
        score = g.goals[g.goals.t < q - LAG]
        gd = int((score.team_id == t).sum() - (score.team_id != t).sum())
        pos_out = g.position(t, out, q - LAG)
        pos_in = g.position(t, p, q - LAG)
        feats = [1., group == "same", group == "unknown", (s.minute - 65.) / 25.,
                 np.clip(gd, -3, 3) / 3., np.log1p(donor_hist[0].sum()) / 4.,
                 bool(pos_out), side(pos_out), bool(pos_in), side(pos_in),
                 bool(pos_in and pos_out and pos_in == pos_out)]
        times, zs = g.after(t, p, q, end)
        seen = np.zeros((len(KS), 9))
        targets = np.zeros_like(seen)
        for j, k in enumerate(KS):
            if not k:
                targets[j] = counts(zs)
            elif k <= len(zs):
                clock = times[k - 1] + LAG + EPS
                seen[j] = counts(zs[:k])
                targets[j] = counts(zs[times >= clock])
        all_times, _ = g.actions(t, p)
        # Wyscout rounds substitutions to the minute. A personal action may be observed
        # before the published notice; require that BOTH sources are available for D12.
        first_q = max(q, all_times[0] + LAG + EPS) if len(all_times) else np.inf
        common = counts(zs[times >= first_q])
        first_seen = g.hist(t, p, first_q) if np.isfinite(first_q) else np.zeros(9)
        band = ("primary" if 46 <= s.minute <= 85 and s.period == 2 else
                "firsthalf" if s.period == 1 else "other_secondhalf")
        rows.append(dict(league=league, match_id=g.fx.match_id, team=t, player=p, minute=s.minute,
                         split=g.fx.split, band=band, group=group, own=own, pre=donor_pre,
                         hist=donor_hist, att=att, n=n, x=feats, seen=seen, y=targets,
                         common=common, first_seen=first_seen))
    return rows


def pack(rows):
    return {key: np.asarray([r[key] for r in rows]) for key in rows[0]}


def loss(probs, target):
    return -(target * np.log(probs)).sum(-1)


def fit_r1(own, donor, y, groups):
    ans = {}
    for group in ("same", "different"):
        ix = groups == group if group == "same" else groups != "same"
        # Unknown role uses the nonmatching gate, but is reported separately.
        grid = np.linspace(0, 1, 21)
        ans[group] = float(min(grid, key=lambda w: loss((1-w)*own[ix] + w*donor[ix], y[ix]).sum()))
    return ans


def r1_probs(own, donor, groups, weights):
    w = np.where(groups == "same", weights["same"], weights["different"])[:, None]
    return (1. - w) * own + w * donor


def fit_gate(x, own, donor, y):
    def fun(beta):
        w = expit(x @ beta)[:, None]
        p = own + w * (donor - own)
        grad = x.T @ ((-y * (donor - own) / p).sum(-1) * (w * (1 - w))[:, 0])
        return loss(p, y).sum() + (beta[1:]**2).sum()/2, grad + np.r_[0., beta[1:]]
    opt = minimize(fun, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   bounds=[(-12, 12)]*x.shape[1], options={"maxiter": 500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def attention(a, n, beta):
    logits = a @ beta
    logits = np.where(np.arange(a.shape[1])[None] < n[:, None], logits, -np.inf)
    return norm(np.exp(logits - np.max(logits, axis=1, keepdims=True)))


def fit_attention(a, n, x, own, donors, y, gate):
    d = x.shape[1]
    def fun(beta):
        w = expit(x @ beta[:d])[:, None]
        att = attention(a, n, beta[d:])
        pool = (att[:, :, None] * donors).sum(1)
        p = own + w * (pool - own)
        grad_logp = -y / p
        gate_grad = x.T @ ((grad_logp * (pool - own)).sum(-1) * (w * (1 - w))[:, 0])
        neighbor_grad = np.einsum("ij,ikj->ik", grad_logp*w, donors - pool[:,None,:])
        att_grad = np.einsum("ik,ikd->d", neighbor_grad * att, a)
        reg = beta.copy()
        reg[0] = 0.
        return loss(p, y).sum() + (reg**2).sum()/2., np.r_[gate_grad, att_grad]+reg
    opt = minimize(fun, np.r_[gate, np.zeros(a.shape[-1])], method="L-BFGS-B",
                   jac=True, bounds=[(-12, 12)]*(d + a.shape[-1]), options={"maxiter": 500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def fit(rows):
    d = pack([r for r in rows if r["split"] == "cal" and r["band"] == "primary"])
    y = d["y"][:, 0]
    pre, hist, own, x = d["pre"][:, 0], d["hist"][:, 0], d["own"], d["x"]
    strength = min((2, 5, 10, 20, 40, 80),
                   key=lambda k: loss(norm(hist + k*pre), y).sum())
    live = norm(d["hist"] + strength*d["pre"])
    pars = dict(strength=strength, fit_subs=len(y), fit_events=int(y.sum()))
    for name, donor in (("live", live[:,0]), ("static", pre)):
        pars[f"r1_{name}"] = fit_r1(own, donor, y, d["group"])
        pars[f"r2_{name}"] = fit_gate(x, own, donor, y)
    pars["r3"] = fit_attention(d["att"], d["n"], x, own, live, y, pars["r2_live"])
    # Shared own-evidence strength chosen on calibration using the frozen R1 entry mixture.
    prior = r1_probs(own, live[:, 0], d["group"], pars["r1_live"])[:,None,:]
    pars["own_strength"] = min((2, 5, 10, 20, 40, 80),
                               key=lambda k: loss(norm(k*prior + d["seen"][:,1:]), d["y"][:,1:]).sum())
    return pars


def probabilities(d, pars):
    own, pre, hist, x = d["own"], d["pre"], d["hist"], d["x"]
    live = norm(hist + pars["strength"] * pre)
    ans = {"self": own, "copy": live[:,0], "copy_static": pre[:,0]}
    for name, donor in (("live", live[:,0]), ("static", pre[:,0])):
        ans[f"R1_{name}"] = r1_probs(own, donor, d["group"], pars[f"r1_{name}"])
        gate = expit(x @ np.asarray(pars[f"r2_{name}"]))[:,None]
        ans[f"R2_{name}"] = (1-gate)*own + gate*donor
    b = np.asarray(pars["r3"])
    gate = expit(x @ b[:x.shape[1]])[:,None]
    w = attention(d["att"], d["n"], b[x.shape[1]:])
    ans["R3"] = (1-gate)*own + gate*(w[:,:,None]*live).sum(1)
    for key, prob in ans.items():
        if not (np.isfinite(prob).all() and np.all(prob > 0) and np.allclose(prob.sum(-1), 1)):
            raise ValueError(f"Invalid conditional probabilities for {key}")
    return ans

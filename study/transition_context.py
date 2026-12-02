"""D7 kickoff and dismissal, D8 signalled tactical shifts, D9 clock-matched teammate windows."""
from collections import defaultdict

import numpy as np

from transition_data import EPS, LAG, counts, norm
from transition_models import loss, role_group, side

DISCOUNTS = (0., .25, .5, .75, 1.)
PERSON_STRENGTH = 12.


class Tally:
    def __init__(self):
        self.values = defaultdict(lambda: np.zeros(4))
        self.cases = []
        self.speed = []
        self.red_counts = []
        self.eligible = []

    def add(self, g, league, experiment, stratum, model, ref, model_sum, base_sum, events, queries=1, metric="zone"):
        self.values[(g.fx.split, league, g.fx.match_id, experiment, stratum, model, ref, metric)] += [
            model_sum, base_sum, events, queries]


def ipf(prior, rows, cols):
    table = np.maximum(prior, 1e-12)
    for _ in range(300):
        table = table * (rows/table.sum(1))[:,None]
        table = table * (cols/table.sum(0))
        if np.max(np.abs(table.sum(1)-rows)) < 1e-9:
            break
    if not (np.allclose(table.sum(1), rows, atol=1e-8) and np.allclose(table.sum(0), cols, atol=1e-8)):
        raise ValueError("Kickoff IPF failed to recover both marginals")
    return norm(table)


def priors_for(g, profile, t, ps):
    return np.stack([profile.player(t, p, g.roles.get((t, p), "UNK")) for p in ps])


def d7(g, profile, league, a):
    for t in g.teams:
        starters = g.active(t, 0.)
        if not starters:
            raise ValueError(f"No starters in {g.fx.match_id}, {t}")
        pp = priors_for(g, profile, t, starters)
        # Issued roster and strictly earlier-day per-minute rates determine kickoff row shares.
        shares = norm(np.asarray([profile.rate(t,p,g.roles.get((t,p),"UNK")) for p in starters]))
        ip = ipf(shares[:,None]*pp, shares, norm(profile.team[t]+1.))
        y = np.stack([counts(g.after(t, p, 0., g.half_end)[1]) for p in starters])
        for m, prob in (("lineup_ipf", ip), ("lineup_geometric", norm(np.sqrt(ip*pp)))):
            a.add(g, league, "D7", "kickoff_firsthalf", m, "self", loss(prob, y).sum(),
                  loss(pp,y).sum(), y.sum())
    for s in g.reds.itertuples():
        t = s.team_id
        if t not in g.teams or s.player_id not in g.active(t, max(0., s.t-EPS)):
            # Bench or already dismissed players do not change on-pitch numbers.
            continue
        q = s.t+LAG+EPS
        survivors = [p for p in g.active(t, s.t) if p != s.player_id]
        if not survivors:
            continue
        pp = priors_for(g, profile, t, survivors)
        before = np.stack([g.hist(t,p,q) for p in survivors])
        by = np.stack([counts(g.after(t,p,q,q+900)[1]) for p in survivors])
        pre_share = norm(np.asarray([profile.rate(t,p,g.roles.get((t,p),"UNK")) for p in survivors]))
        live_share = norm(before.sum(1) + 30*pre_share)
        live = norm(PERSON_STRENGTH*pp + before)
        # Compare continued individual allocation to imposing pre-card team zone proportions.
        team_before = before.sum(0) + g.hist(t,s.player_id,q)
        fixed_cols = norm(team_before + 12*norm(profile.team[t]+1.))
        match_margins = ipf(live*live_share[:,None], live_share, fixed_cols)
        for name, p1, p0, ref in (("continue_live",live,pp,"self"),
                                  ("preserve_team_marginal",match_margins,live,"continue_live")):
            a.add(g,league,"D7","red_survivors_15min",name,ref,loss(p1,by).sum(),loss(p0,by).sum(),by.sum())
        a.add(g,league,"D7","red_survivors_15min","renormalized_live","renormalized_pregame",
              loss(live_share,by.sum(1)),loss(pre_share,by.sum(1)),by.sum(),metric="actor")
        # Count changes in the whole observed team's zone allocation, including the dismissed
        # player's pre-card work and all post-card entrants, in equally long windows.
        ys_pre = np.zeros(9)
        ys_post = np.zeros(9)
        for (tm,p),_ in g.by_player.items():
            if tm == t:
                ys_pre += counts(g.after(t,p,max(0.,s.t-900.),s.t)[1])
                ys_post += counts(g.after(t,p,q,q+900.)[1])
        a.red_counts.append([g.fx.split,league,g.fx.match_id,t,s.player_id,s.period,float(s.sec),
                             *ys_pre.astype(int),*ys_post.astype(int)])


def d8(g, profile, league, a):
    for t,p,at,old,new in g.position_changes:
        history = g.position_history[t,p]
        future_change = [u for u,pos in history if u > at and pos != new]
        next_change = min(future_change, default=np.inf)
        q = at+LAG+EPS
        end = min(q+900.,next_change)
        ts, zs = g.after(t,p,q,end)
        prior = profile.player(t,p,g.roles.get((t,p),"UNK"))
        old_counts = g.hist(t,p,at+LAG)  # strictly before the announcement
        known = np.vstack([np.zeros(9), np.cumsum(np.eye(9)[zs],axis=0)])
        # All observations after the change (including the two-second notice delivery gap).
        all_times, all_zs = g.after(t,p,at,end)
        post = np.vstack([np.zeros(9),np.cumsum(np.eye(9)[all_zs],axis=0)])
        n_visible = np.searchsorted(all_times,ts-LAG,side="left")
        pre = 12.*prior
        losses = {}
        for f in DISCOUNTS:
            pred = norm(pre+f*old_counts+post[n_visible])
            losses[f] = -np.log(pred[np.arange(len(ts)),zs]).sum()
        for f in DISCOUNTS:
            a.add(g,league,"D8","changed_postshift",f"discount_{f:g}","all_history",
                  losses[f],losses[1.],len(zs))
        a.cases.append([g.fx.split,league,g.fx.match_id,t,p,old,new,at,len(zs),
                        *[losses[f] for f in DISCOUNTS]])
        # An identifiable lateral move must have different preferred empirical lanes
        # for the old/new announced positions, estimated only on earlier fixture dates.
        if side(old) == side(new):
            continue
        pre_old, pre_new = profile.shifts[old], profile.shifts[new]
        lane0 = pre_old.reshape(3,3).sum(0).argmax()
        lane1 = pre_new.reshape(3,3).sum(0).argmax()
        if min(pre_old.sum(),pre_new.sum()) < 30 or lane0 == lane1:
            continue
        # First prefix k whose predicted lane mode equals the new-position template;
        # observation ends at the next changed position, 15 minutes, or the match end.
        for f in DISCOUNTS:
            scores = (pre+f*old_counts+known).reshape(-1,3,3).sum(1)
            hit = np.flatnonzero(scores.argmax(1)==lane1)
            a.speed.append([g.fx.split,league,g.fx.match_id,t,p,at,old,new,int(lane0),int(lane1),
                            f,len(zs),int(hit[0]) if len(hit) else None])


def teammate_loss(g, profile, t, q, blocked):
    model=base=events=0.
    for p in g.active(t, q-LAG):
        role=g.roles.get((t,p),"UNK")
        if p in blocked or role=="GK":
            continue
        y=counts(g.after(t,p,q,q+900.)[1])
        prior=profile.player(t,p,role)
        live=norm(12.*prior+g.hist(t,p,q))
        model+=loss(live,y)
        base+=loss(prior,y)
        events+=y.sum()
    return model,base,events


def d9(g, profile, league, a):
    primary=g.subs[(g.subs.minute>=46)&(g.subs.minute<=85)&(g.subs.period==2)]
    for (t,at), h in primary.groupby(["team_id","t"]):
        q=at+LAG+EPS
        opp=next(z for z in g.teams if z!=t)
        excluded = set(h.entrant) | set(h.outgoing)
        groups=[role_group(g.roles.get((t,r.entrant),"UNK"),g.roles.get((t,r.outgoing),"UNK"))
                for r in h.itertuples()]
        group="different" if "different" in groups else "unknown" if "unknown" in groups else "same"
        nearby=g.subs[(g.subs.team_id==opp)&(g.subs.t>=at-300.)&(g.subs.t<q+900.)]
        recent_red=g.reds[(g.reds.t>=at-300.)&(g.reds.t<q+900.)]
        clean=nearby.empty and recent_red.empty
        a.eligible.append([g.fx.split,league,g.fx.match_id,t,at,group,clean])
        if not clean:
            continue
        tr=teammate_loss(g,profile,t,q,excluded)
        ct=teammate_loss(g,profile,opp,q,set())
        if min(tr[2],ct[2])<=0:
            continue
        for stratum in ("all",group):
            for prefix,r in (("post_sub",tr),("control",ct)):
                a.add(g,league,"D9",stratum,"continue_live","self",r[0],r[1],r[2],
                      metric=f"{prefix}_zone")
            # The unit is a pair of simultaneously issued windows. Both members
            # live inside the resampled match, preserving covariance.
            gain_t=(tr[1]-tr[0])/tr[2]
            gain_c=(ct[1]-ct[0])/ct[2]
            a.add(g,league,"D9",stratum,"post_sub","control",gain_t,gain_c,1,metric="paired_gain_difference")

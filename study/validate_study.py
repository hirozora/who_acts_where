"""Independent first-half input replay from Wyscout JSON; benchmark/audit the new study panel."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
# window_roles.panel reads only the legacy processed event and on-pitch input tables.
sys.path.insert(0, str(DIR.parents[1]))
from window_roles import panel as original_panel
from window_joint import add_rates_and_other
sys.path.insert(0, str(DIR.parents[1] / "method_study"))
from teammate_histories import historical_lanes

MARKS = {
    ("Pass", "Simple pass"): "short_pass", ("Pass", "High pass"): "long_pass",
    ("Pass", "Launch"): "long_pass", ("Pass", "Cross"): "cross", ("Pass", "Smart pass"): "through_ball",
    ("Pass", "Head pass"): "head_pass", ("Others on the ball", "Acceleration"): "carry",
    ("Duel", "Ground attacking duel"): "take_on", ("Shot", "Shot"): "shot",
    ("Others on the ball", "Clearance"): "clearance", ("Others on the ball", "Touch"): "touch",
}
CUTS = (15, 30)


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def summarize(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def bit_equal(x, y):
    left, right = np.asarray(x), np.asarray(y)
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def histogram(rows, lo, hi):
    out = defaultdict(lambda: np.zeros(9, dtype='i8'))
    for team, pid, sec, z, _ in rows:
        if lo <= sec < hi:
            out[team, pid][z] += 1
    return out


def normalize(x):
    return x / np.sum(x)


def reference(release):
    config = read_json(release / "configs/data/England_train.json")
    if config["position_overrides"] or config["card_overrides"]:
        raise ValueError("Handle development corrections explicitly in the independent England reference.")
    raw = release / "data/raw"
    fx = sorted(read_json(release / config["train_manifest"]), key=lambda x: (x["kickoff"], x["match_id"]))
    assert len(fx) == 266
    ids = {r["match_id"] for r in fx}
    players = {r["wyId"]: r["role"]["code2"] for r in read_json(raw / "entities/players.json")}
    roster = {}
    for match in read_json(raw / "matches/matches_England.json"):
        mid = match["wyId"]
        if mid not in ids:
            continue
        game = {}
        for tid, side in match["teamsData"].items():
            formation = side["formation"]
            start = {p["playerId"]: 0.0 for p in formation["lineup"]}
            end = {}
            subs = formation["substitutions"]
            if subs not in ("null", None):
                for s in subs:
                    start[s["playerIn"]] = s["minute"]
                    end[s["playerOut"]] = s["minute"]
            for p in [*formation["lineup"], *formation["bench"]]:
                pid=p["playerId"]
                if pid in start:
                    game[int(tid), pid] = (start[pid], end.get(pid, np.inf))
        roster[mid] = game
    events = defaultdict(list)
    red = defaultdict(dict)
    ignored = Counter()
    for e in read_json(raw / "events/events_England.json"):
        mid = e["matchId"]
        if mid not in ids or e["matchPeriod"] != "1H":
            continue
        pid, sec = int(e["playerId"]), float(e["eventSec"])
        if any(t["id"] in (1701, 1703) for t in e["tags"]):
            red[mid][pid] = min(sec, red[mid].get(pid, np.inf))
        action = MARKS.get((e["eventName"], e["subEventName"]))
        if not action or not pid:
            ignored["unmapped" if not action else "unknown_player"] += 1
            continue
        pos = e["positions"][0]
        x, y = pos["x"], pos["y"]
        assert 0 <= x <= 100 and 0 <= y <= 100
        events[mid].append((int(e["teamId"]), pid, sec, 3*min(x*3//100, 2)+min(y*3//100, 2), int(e["id"])))
    original = release / "data/processed/England_train"
    frame = pd.read_parquet(original / "actions.parquet", columns=["match_id","event_id","period","event_sec","zone","team_id","player_id"])
    frame = frame[frame.period == "1H"].sort_values("event_id")
    direct = pd.DataFrame([(*row, mid) for mid, rows in events.items() for row in rows],
                          columns=["team_id", "player_id", "event_sec", "zone", "event_id", "match_id"]).sort_values("event_id")
    validated = ["match_id", "event_id", "event_sec", "zone", "team_id", "player_id"]
    for col in validated:
        assert bit_equal(direct[col].to_numpy(), frame[col].to_numpy().astype(direct[col].dtype)), col
    assert len(direct)==len(frame)
    by_day = defaultdict(list)
    for order, r in enumerate(fx):
        by_day[datetime.fromtimestamp(r["kickoff"], timezone.utc).date().isoformat()].append((order,r["match_id"]))
    past_player, past_role, past_clubrole = [defaultdict(lambda: np.zeros(9,dtype='i8')) for _ in range(3)]
    windows = {}
    past_lanes = defaultdict(list)
    past_rate = defaultdict(lambda: np.zeros(2))
    out_hist = defaultdict(lambda: np.zeros(10))
    def minutes(start,end,red_sec,a,b):
        return max(0., min(b,end,red_sec/60.) - max(start,a))

    for day, fixtures in sorted(by_day.items()):
        additions = []
        lane_additions, other_additions, rate_additions = [], [], []
        for order, mid in fixtures:
            rows = events[mid]
            completed = histogram(rows, 0, 2700)
            additions.extend((team, pid, z) for (team,pid),z in completed.items())
            for (team,pid),(start,end) in roster[mid].items():
                dur=minutes(start,end,red[mid].get(pid,np.inf),0.,45.)
                if dur>0.:
                    role=players[pid]
                    val=[completed[team,pid].sum(),dur]
                    rate_additions.append((team,pid,role,val))
            teams = {int(tid) for tid,pid in roster[mid]}
            for team in teams:
                lane_additions.append((team,{pid:z.reshape(3,3).sum(0) for (tid,pid),z in completed.items() if tid==team}))
            for cut in CUTS:
                prefix = histogram(rows, (cut-15)*60, cut*60-2)
                future = histogram(rows, cut*60, (cut+15)*60)
                for team in teams:
                    named = sorted(pid for (tid,pid),(start,end) in roster[mid].items()
                                   if tid == team and start<=cut<end and cut*60 < red[mid].get(pid,np.inf))
                    outsider = sum((v for (t,p),v in future.items() if t==team and p not in named),np.zeros(9,dtype='i8'))
                    all_y = sum(int(v.sum()) for (t,_),v in future.items() if t==team)
                    other_additions.append((team,cut,np.r_[outsider,all_y]))
                    if order<88:
                        continue
                    h=out_hist[cut]; c=out_hist[team,cut]
                    overall_mass=(h[:9].sum()+1.)/(h[-1]+2.)
                    outside_mass=(c[:9].sum()+500.*overall_mass)/(c[-1]+500.)
                    outside_zone=normalize(c[:9]+30.*normalize(h[:9]+1.))
                    rates=[]
                    ps = []
                    freqs = []
                    rps = []
                    for pid in named:
                        role = players[pid]
                        rp = normalize(past_clubrole[team,role]+60*normalize(past_role[role]+1.))
                        rps.append(rp)
                        freqs.append(past_player[team,pid].copy())
                        ps.append(normalize(past_player[team,pid] + 20*rp))
                        ct,tm=past_rate['player',team,pid]
                        gr,gm=past_rate['role',role]
                        cr,cm=past_rate['club',team,role]
                        # Match the historical kernel's operation grouping exactly.
                        rr=(gr+1.)/(gm+2.)
                        rate=(cr+180.*rr)/(cm+180.)
                        dur=minutes(*roster[mid][team,pid],red[mid].get(pid,np.inf),cut-15.,cut-2./60.)
                        rates.append((ct,tm,rate,dur))
                    windows[mid,team,cut] = dict(
                        ids=np.array(named), roles=np.array([players[p] for p in named]),
                        recent=np.stack([prefix[team,p] for p in named]),
                        target=np.stack([*[future[team,p] for p in named],outsider]),
                        historical=np.stack(freqs),role_prior=np.stack(rps),prior=np.stack(ps),day=day,
                        rates=np.asarray(rates), outside_mass=outside_mass,outside_zone=outside_zone,legacy_lanes=[
                        np.asarray([prior_game.get(pid,np.zeros(3,dtype='i8')) for prior_game in past_lanes[team]]) for pid in named])
        for team,pid,z in additions:
            role = players[pid]
            past_player[team,pid]+=z
            past_role[role]+=z
            past_clubrole[team,role]+=z
        for team,lane in lane_additions:
            past_lanes[team].append(lane)
        for team,cut,v in other_additions:
            out_hist[team,cut] += v
            out_hist[cut] += v
        for team,pid,role,val in rate_additions:
            for key in [('player',team,pid),('role',role),('club',team,role)]:
                past_rate[key] += val
    assert len(windows)==(266-88)*4
    old, old_arr, _ = original_panel(original)
    original_rates, original_other, _ = add_rates_and_other(old,original)
    original_lanes = historical_lanes(original,old)
    for key, g in old[old.active].groupby(["game","team","cut"],sort=False):
        w=windows[key]
        g=g.sort_values("player")
        ix=g.index.to_numpy()
        assert bit_equal(w["ids"],g.player.to_numpy().astype(w["ids"].dtype))
        assert bit_equal(w["roles"],g.role.to_numpy(dtype=w["roles"].dtype))
        for a,b in [("recent","hist"),("target","outcome"),("historical","entire"),("role_prior","role")]:
            va = w[a][:-1] if a=="target" else w[a]
            assert bit_equal(va.astype('f8'),old_arr[b][ix]), (key,a)
        expected=old_arr['entire'][ix]+20*old_arr['role'][ix]
        expected /= expected.sum(axis=1,keepdims=True)
        assert bit_equal(w['prior'],expected),(key,'prior')
        raw_lanes=np.zeros((len(g), original_lanes.shape[1],3))
        for i,lg in enumerate(w.pop('legacy_lanes')):
            raw_lanes[i,1:1+len(lg)] = lg
        assert bit_equal(raw_lanes,original_lanes[ix]),(key,'past lanes')
        w['legacy_lanes']=raw_lanes
        legacy_rates = np.array([original_rates[*key,pid] for pid in g.player])
        om,oz,oy,total=original_other[key]
        assert bit_equal(w['rates'],legacy_rates),(key,'rates',np.max(abs(w['rates']-legacy_rates)))
        assert bit_equal(w['outside_mass'],om) and bit_equal(w['outside_zone'],oz),(key,'OTHER distribution')
        assert bit_equal(w['target'][-1],oy.astype('i8')) and total==int(w['target'].sum())
    details=dict(legacy_input_files=["data/processed/England_train/actions.parquet","data/processed/England_train/onpitch.parquet"],
                 previous_outcomes_predictions_or_checkpoints_read=False,raw_development_matches=len(ids),warmup_matches=88,
                 raw_first_half_events=len(frame),raw_marks_with_unattributed_actor_excluded=ignored["unknown_player"],
                 legacy_panel_matches=178,legacy_team_cut_windows=len(windows),compared_event_fields=validated,
                 active_named_player_windows=int(old.active.sum()),raw_legacy_bitwise_fields=["ids","roles","recent","named_targets","historical_counts","role_prior","prior"],
                 other_targets=int(sum(w['target'][-1].sum() for w in windows.values())),
                 targets_including_other=int(sum(w['target'].sum() for w in windows.values())))
    return windows,details


def legacy_forecast(w, gate, live_strength):
    x=w["recent"].astype(float)
    prior9=w["prior"].reshape(-1,3,3)
    recent9=x.reshape(-1,3,3)
    prior_lane=prior9.sum(1)
    recent_lane=recent9.sum(1)
    n=recent_lane.sum(1,keepdims=True)
    live=(recent_lane+2*prior_lane)/(n+2)
    historical=w["legacy_lanes"]
    game_size=historical.sum(-1)
    historical_count=game_size.sum(1)
    day_weight=game_size/np.maximum(historical_count[:,None],1)
    smoothed=(historical+5*prior_lane[:,None])/(game_size[...,None]+5)
    spread=np.sqrt((day_weight[...,None]*(smoothed-prior_lane[:,None])**2).sum(1))
    side=prior_lane[:,0]-prior_lane[:,2]
    game_side=smoothed[:,:,0]-smoothed[:,:,2]
    side_sd=np.sqrt((day_weight*(game_side-side[:,None])**2).sum(1))
    prior_depth=prior9.sum(2)@np.arange(3)
    current_depth=(recent9.sum(2)@np.arange(3)+2*prior_depth)/(n[:,0]+2)
    common=np.column_stack([np.log1p(n[:,0]),np.log1p((game_size>0).sum(1)),np.log1p(historical_count),
                            prior_lane[:,1],abs(side),prior_depth,abs(live[:,1]-prior_lane[:,1]),
                            abs((live[:,0]-live[:,2])-side),abs(current_depth-prior_depth),
                            spread[:,1],side_sd,w["roles"]=="DF",w["roles"]=="GK",w["roles"]=="FW"])
    specific=np.stack([np.broadcast_to([0.,1.,0.],prior_lane.shape),prior_lane,live-prior_lane,spread],axis=-1)
    raw=np.concatenate((np.repeat(common[:,None],3,axis=1),specific),axis=-1)
    features=["log_current_count","log_historical_match_count","log_historical_action_count",
              "pregame_central_probability","pregame_lateral_asymmetry","pregame_mean_depth","absolute_live_central_shift",
              "absolute_live_wing_contrast_shift","absolute_live_depth_shift","historical_central_sd","historical_wing_contrast_sd",
              "role_DF","role_GK","role_FW","is_central","pregame_lane_probability","live_minus_pregame_lane","historical_lane_sd"]
    standardized=(raw-np.array(gate["mean"]))/np.array(gate["scale"])
    standardized=np.concatenate([np.ones_like(standardized[...,:1]),standardized],axis=-1)
    k=10.*np.exp(5.*np.tanh((standardized@np.asarray(gate["weights"]))/5.))
    lane=(recent_lane+k*prior_lane)/(n+k)
    lane/=lane.sum(1,keepdims=True)
    depth=(x+64.*w["prior"]).reshape(-1,3,3)
    depth/=depth.sum(1,keepdims=True)
    z=(depth*lane[:,None]).reshape(-1,9)
    count,mins,role,exp=w["rates"].T
    pre=(count+180.*role)/(mins+180.)
    rate=(x.sum(1)+live_strength*pre)/(exp+live_strength)
    actor=(1.-w["outside_mass"])*rate/rate.sum()
    return np.vstack([actor[:,None]*z,w["outside_mass"]*w["outside_zone"]]),features


def compatibility(windows, details, cfg, release):
    from window_count_uncertainty import window_vectors
    live_k=cfg["actor_strength"]
    g=cfg["gate"]
    _, names=legacy_forecast(next(iter(windows.values())),g,live_k)
    settings=dict(z_prior=[0,20.],actor_history_prior_minutes=180.,actor_live_prior_minutes=live_k)
    original_settings=dict(features=names,centers=g["mean"],scales=g["scale"],weights_with_intercept=g["weights"])
    original=window_vectors(release/"data/processed/England_train",{"lane_gate":original_settings},settings)
    count=0
    total=0
    affected=[]
    maxerr=0.
    for _,key,p,y in original:
        w=windows[key]
        q,_=legacy_forecast(w,g,live_k)
        count+=1
        total+=q.size
        assert bit_equal(y.astype('i8'),w['target'].ravel())
        if not bit_equal(q.ravel(),p):
            maxerr=max(maxerr,float(np.max(abs(q.ravel()-p))))
            affected.append([int(k) for k in key])
    assert count==len(windows)
    details["raw_vs_original_forecast"]=dict(parameters="fresh full_study Wyscout fit; original 20/60 prior and 64 depth; same new 19 gate coefficients and actor strength",
                                              windows=count,cell_probabilities=total,non_bitwise_windows=len(affected),
                                              maximum_probability_error=maxerr,example_keys=affected[:3])
    return len(affected)==0


def study_departures(windows, dir_):
    """Validate the newly declared main query on the shared 266 English matches."""
    from core import load_panel
    panel=load_panel(dir_/"panel.npz")
    fixtures=pd.read_parquet(dir_/"fixtures.parquet")
    ids=sorted({k[0] for k in windows})
    allowed=fixtures.loc[fixtures.split.isin(["warmup","cal","dev"]),"match_id"].tolist()
    filt=[("match_id","in",allowed),("primary","==",True)]
    all_actions=pd.read_parquet(dir_/"actions.parquet",filters=filt)
    first=all_actions[(all_actions.period==1) & (all_actions.sec<2700)]
    by_match=dict(tuple(first.groupby("match_id")))
    rosters=pd.read_parquet(dir_/"roster.parquet",filters=[("match_id","in",allowed)])
    rosters=dict(tuple(rosters.groupby(["match_id","team_id"])))
    subs=pd.read_parquet(dir_/"subs.parquet",filters=[("match_id","in",allowed)])
    orig_m={key:set(g.minute) for key,g in subs.groupby(["match_id","team_id"])}
    ix=np.flatnonzero(np.isin(panel["match_id"],ids)&np.isin(panel["minute"],[15,30]))
    seen_keys=set()
    counts=Counter()
    for i in ix:
        key=tuple(int(panel[k][i]) for k in ("match_id","team_id","minute"))
        assert key in windows and key not in seen_keys
        seen_keys.add(key)
        mid,team,cut=key
        sec=60*cut
        w=windows[key]
        r=rosters[mid,team]
        pick=(r.start_period==1)&(r.start_sec<sec-2)&((r.end_period>1)|(r.end_sec>=sec-2))
        named=np.sort(r[pick].player_id.to_numpy(dtype=int))
        active=panel['active'][i].copy()
        active[-1]=False
        assert np.array_equal(panel['players'][i][active],named)
        game=by_match[mid][by_match[mid].team_id==team]
        def grid(lo,hi):
            rows=game[(game.sec>=lo)&(game.sec<hi)]
            slots=np.searchsorted(named,rows.player_id.to_numpy())
            known=np.isin(rows.player_id,named)
            slots[~known]=len(named)
            return np.bincount(9*slots+rows.z.to_numpy(int),minlength=9*(len(named)+1)).reshape(-1,9)
        rec,y=grid(sec-900,sec-2),grid(sec,sec+900)
        check_recent=panel['recent'][i][active]
        check_y=np.vstack([panel['y'][i][active],panel['y'][i,-1]])
        assert np.array_equal(check_recent,rec[:-1]), (key,'prefix')
        assert np.array_equal(check_y,y), (key,'future')
        counts['windows_validated_against_new_spec']+=1
        counts['diff_roster']+=not np.array_equal(named,w['ids'])
        if not np.array_equal(named,w['ids']):
            if {cut-1,cut} & orig_m.get((mid,team),set()):
                counts['diff_roster_on_recorded_substitution_minute']+=1
            else:
                counts['diff_roster_other']+=1
        else:
            counts['same_roster_diff_recent']+=not np.array_equal(check_recent,w['recent'])
            counts['same_roster_diff_y']+=not np.array_equal(check_y,w['target'])
            counts['same_roster_diff_priors']+=not np.array_equal(panel['pregame'][i,active],w['prior'])
            counts['same_roster_diff_historical_counts']+=not np.array_equal(panel['history_counts'][i,active],w['historical'])
        counts['diff_total_y']+=int(y.sum())!=int(w['target'].sum())
    assert seen_keys==set(windows)
    counts['legacy_eligible_windows']=len(windows)
    return dict(counts)


def realtime(dir_, source, n):
    from core import load_panel,predict,config,take
    cfg=config(source)
    p=load_panel(dir_/'panel.npz')
    options=np.flatnonzero(p['split'].astype(str)=='dev')
    chosen=np.random.default_rng(20261202).choice(options,n,replace=n>len(options))
    lat=[]
    for i in list(chosen[:32])+list(chosen):
        one=take(p,slice(i,i+1))
        begin=perf_counter_ns()
        q=predict(one,cfg,only=['M5'])['M5']
        elapsed=perf_counter_ns()-begin
        assert abs(q.sum()-1)<1e-10
        lat.append(elapsed*1e-6)
    lat=np.array(lat[32:])
    model=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),None)
    return dict(provider=source,scope="one team-window M5 forward including feature construction from cached count sufficient statistics; excludes upstream event delivery, raw-event conversion, rebuilding past-date aggregate tables and disk I/O",
                service_latency_measured=False,clock="time.perf_counter_ns wall clock",warmup=32,n=n,cpu=model,platform=platform.platform(),
                numpy=np.__version__,milliseconds=dict(p50=float(np.median(lat)),p95=float(np.quantile(lat,.95)),p99=float(np.quantile(lat,.99))),
                delivery_assumption="2 seconds of causal visibility lag before the model is invoked; not a provider latency measurement")


def legal_prefix(g,actions,roster,halves,cut):
    from panels import Game
    period=1 if cut<45 else 2
    t=(cut-45*(period-1))*60-2.
    started=(roster.start_period<period)|((roster.start_period==period)&(roster.start_sec<t))
    r=roster[started].copy()
    future_end=(r.end_period>period)|((r.end_period==period)&(r.end_sec>=t))
    r.loc[future_end,'end_period']=3
    r.loc[future_end,'end_sec']=0.
    events=actions[(actions.period<period)|((actions.period==period)&(actions.sec<t))]
    # True current-period end time is unknown at issue. Retain completed prior period length only.
    h=halves.copy()
    h.loc[h.period>=period,'end_sec']=2700.
    return Game(g.fx,events,r,h)


def edge_test():
    from types import SimpleNamespace
    from panels import Game,History,window
    f=SimpleNamespace(match_id=1,date='2000-01-01',split='dev',home_id=100,away_id=101)
    a=pd.DataFrame([(100,1,1,897.999,1,0,'shot'),(100,1,1,898.,2,1,'shot'),
                    (100,1,1,899.,3,2,'shot'),(100,2,1,900.,4,3,'shot'),(100,2,1,1799.9,5,4,'shot'),
                    (100,2,1,1800.,6,5,'shot'),(100,2,1,2800.,7,6,'shot'),(100,2,2,897.999,8,0,'shot'),
                    (100,2,2,898.,9,1,'shot'),(100,2,2,900.,10,2,'shot')],columns='team_id player_id period sec seq z mark'.split())
    r=pd.DataFrame([(100,1,1,0.,1,898.,'DF',0),(100,2,1,898.,3,0.,'DF',0),
                    (101,3,1,0.,3,0.,'DF',0)],columns='team_id player_id start_period start_sec end_period end_sec role position'.split())
    h=pd.DataFrame({'period':[1,2],'end_sec':[2832.,2830.]})
    g=Game(f,a,r,h)
    first=window(g,History(),100,15)
    assert list(first['players'][first['active']])==[1,-1]
    assert first['recent'].sum()==1 and first['recent'][0,0]==1
    assert first['y'].sum()==2 and first['y'][-1,3]==1 and first['y'][-1,4]==1
    second=window(g,History(),100,60)
    assert list(second['players'][second['active']])==[2,-1]
    assert second['recent'].sum()==1 and second['y'].sum()==1 and second['y'][0,2]==1
    assert second['seen'][0,6]==1 and window(g,History(),100,60,include_added=False)['seen'][0,6]==0
    return dict(left_inclusive_target=True,right_exclusive_target=True,
                two_second_lag_open=True,roster_announcements_at_delivery_edge_excluded=True,
                previously_departed_future_actor_collected_as_other=True,first_half_stoppage_in_seen_only=True)


def input_audit(folder,source,stage):
    from core import load_panel,take,predict,config,ipf,fit_lane
    from inference import draws_for
    from panels import Game, History, window, packed
    cfg=config(source)
    fx=pd.read_parquet(folder/'fixtures.parquet').sort_values(['date','match_id'])
    select='dev' if stage=='dev' else 'confirm'
    eval_dates=fx.loc[fx.split==select,'date'].unique()
    assert len(eval_dates)>0
    # Full calendar prior audit. Truncation replay uses three dates spanning evaluation, both teams and both halves.
    sample_dates=set(eval_dates[[0,len(eval_dates)//2,-1]].tolist())
    f=fx[fx.date<=max(eval_dates)]
    ids=f.match_id.tolist()
    def groups(name):
        read=pd.read_parquet(folder/(name+'.parquet'),filters=[('match_id','in',ids)])
        if name=='actions':
            read=read[read.primary]
        return dict(tuple(read.groupby('match_id',sort=False)))
    actions,rosters,halves=(groups(k) for k in ('actions','roster','halves'))
    panel=load_panel(folder/'panel.npz')
    target_study=np.flatnonzero(panel['split'].astype(str)==select)
    keys={(int(panel['match_id'][i]),int(panel['team_id'][i]),int(panel['minute'][i])):i for i in target_study}
    prior_counts=defaultdict(lambda: np.zeros(9,dtype='i8'))
    prior=History()
    saved_windows=0
    pred_checks=0
    sample_days=[]
    replay_features=set()
    times=[]
    for day,games in f.groupby('date',sort=True):
        daily_records=[]
        daily_out=[]
        independent_updates=[]
        for fixture in games.itertuples():
            mid=fixture.match_id
            a,r,h=actions[mid],rosters[mid],halves[mid]
            game=Game(fixture,a,r,h)
            daily_records.extend(game.records())
            named_by_game=set(zip(r.team_id,r.player_id))
            for (team,pid),g in a.groupby(['team_id','player_id'],sort=False):
                if (team,pid) in named_by_game:
                    independent_updates.append(((team,pid),np.bincount(g.z.to_numpy('i8'),minlength=9)))
            for cut in (15,30,60,75):
                for team in game.teams:
                    # Prior.Independent day-buffers make all concurrently played fixtures unavailable.
                    key=mid,team,cut
                    if key in keys:
                        i=keys[key]
                        active=panel['active'][i,:-1].astype(bool)
                        players=panel['players'][i,:-1][active]
                        expect=np.stack([prior_counts[team,pid] for pid in players])
                        assert np.array_equal(expect,panel['history_counts'][i,:-1][active]),key
                        saved_windows+=1
                    # Only history up to the last replay date needs the full predictor's rolling history.
                    if day>max(sample_dates):
                        continue
                    row=window(game,prior,team,cut)
                    y=row['y']
                    daily_out.append((team,cut,np.r_[y[-1],y.sum()]))
                    if day not in sample_dates or key not in keys:
                        continue
                    censored=legal_prefix(game,a,r,h,cut)
                    other=window(censored,prior,team,cut)
                    for fld in set(row)-{'y'}:
                        np.testing.assert_array_equal(row[fld],other[fld],err_msg=str((key,fld)))
                        replay_features.add(fld)
                    assert other['y'].sum()==0
                    q=predict(packed([row]),cfg,only=['M5'])['M5']
                    q2=predict(packed([other]),cfg,only=['M5'])['M5']
                    assert bit_equal(q,q2)
                    np.testing.assert_array_equal(q[0],predict(take(panel,slice(i,i+1)),cfg,only=['M5'])['M5'][0])
                    pred_checks+=1
                    for _ in range(3):
                        begin=perf_counter_ns()
                        features=packed([window(censored,prior,team,cut)])
                        predict(features,cfg,only=['M5'])
                        times.append((perf_counter_ns()-begin)*1e-6)
        for k,v in independent_updates:
            prior_counts[k]+=v
        prior.update(daily_records,daily_out)
        if day in sample_dates:
            sample_days.append(str(day))
    assert saved_windows==len(target_study) and pred_checks>0
    r=np.random.default_rng(22)
    # Unequal total outsider masses, padded inactive rows, and different source/anchor odds ratios.
    table=r.uniform(.01,1,(9,12,9)); target=r.uniform(.01,1,(9,12,9))
    table[:,9:11]=0; target[:,9:11]=0
    table/=table.sum((1,2),keepdims=True);target/=target.sum((1,2),keepdims=True)
    fit=ipf(table,target)
    err=float(max(abs(fit.sum(1)-target.sum(1)).max(),abs(fit.sum(2)-target.sum(2)).max()))
    assert err<=1e-10 and bit_equal(fit[:,-1],target[:,-1])
    odds=lambda x: x[:,0,1]*x[:,1,2]/(x[:,0,2]*x[:,1,1])
    np.testing.assert_allclose(odds(table),odds(fit),rtol=5e-13)
    x=r.normal(size=(24,3,19))
    a=r.random((24,3))+.1
    a/=a.sum(1,keepdims=True)
    b=r.poisson(3,size=(24,3))
    y=r.poisson(3,size=(24,3))
    weights1,_=fit_lane(x,a,b,y,'mlp',.1)
    weights2,_=fit_lane(x,a,b,y,'mlp',.1)
    assert bit_equal(weights1,weights2)
    assert bit_equal(draws_for('eng','all',17),draws_for('eng','all',17))
    return dict(provider=source,stage=stage,study_team_windows_history_verified=saved_windows,
                cutoff_truncation_replay_windows=pred_checks,dates=sample_days,input_fields_verified=sorted(replay_features),
                M5_predictions_equal_after_future_deletion=True,match_day_buffer_verified_for_all_named_players=True,
                numerical_ipf_max_error=err,odds_ratio_preservation=True,boot_draws_reproducible=True,
                M6_random_initialization_refit_bitwise_reproducible=True,synthetic= edge_test(),
                incremental_features_plus_M5_cpu_ms=dict(p50=float(np.median(times)),p95=float(np.quantile(times,.95)),
                    n=len(times),scope="prefix event arrays and historical aggregate cache already in memory; includes current cutoff counts, roster, sequence, stats and all M5 features and forward scoring; excludes disk, network and provider lag"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for mode in ("raw-reference","legacy","realtime","inputs"):
        q=sub.add_parser(mode)
        q.add_argument("--out",type=Path,required=True)
        if mode in ("raw-reference","legacy"):
            q.add_argument("--release",type=Path,required=True)
        if mode in ("legacy","realtime","inputs"):
            q.add_argument("--data",type=Path,required=True)
        if mode=="legacy":
            q.add_argument("--model",type=Path,required=True)
        if mode in ("realtime","inputs"):
            q.add_argument("--provider",choices=("wys","sb"),required=True)
            q.add_argument("--runs",type=int,default=1000)
        if mode=="inputs":
            q.add_argument("--stage",choices=("dev","confirm"),required=True)
    args=p.parse_args()
    if args.command in ("raw-reference","legacy"):
        w,r=reference(args.release)
        success=True
        if args.command=="legacy":
            success=compatibility(w,r,read_json(args.model),args.release)
            r["main_spec_distinct_from_legacy"]=study_departures(w,args.data)
        summarize(args.out,r)
        if not success:
            raise AssertionError("Raw legacy compatibility predictions differed; see JSON.")
    elif args.command=="inputs":
        summarize(args.out,input_audit(args.data,args.provider,args.stage))
    else:
        summarize(args.out,realtime(args.data,args.provider,args.runs))


if __name__=="__main__":
    main()

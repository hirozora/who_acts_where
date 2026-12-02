"""D11(c), independent actor-blind event linkage on the 2018 men's World Cup."""
import argparse
import gzip
import json
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

REV = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
BASE = f"https://raw.githubusercontent.com/statsbomb/open-data/{REV}/data"


def download(root):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "overnight_confirmation"))
    from sb_download import fetch
    root.mkdir(parents=True, exist_ok=True)
    for name in ("events", "lineups"):
        (root / name).mkdir(exist_ok=True)
    fetch("matches/43/3", root / "fixtures.json.gz")
    matches = payload(root / "fixtures.json.gz")
    assert len(matches) == 64
    tasks = [(f"{field}/{m['match_id']}", root / field / f"{m['match_id']}.json.gz")
             for m in matches for field in ("events", "lineups")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda t: fetch(*t), tasks))


def payload(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def country(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()
    return {"ir iran": "iran", "korea republic": "south korea", "republic of korea": "south korea"}.get(s, s)


def wy_rows(events):
    rows = []
    for e in events:
        kind = {"Pass":"pass", "Shot":"shot"}.get(e["eventName"])
        pts = e["positions"]
        if kind is None or e["matchPeriod"] not in ("1H","2H") or not pts:
            continue
        rows.append((int(e["matchPeriod"][0]), e["eventSec"], kind, e["teamId"], pts[0]["x"],
                     pts[0]["y"], e["id"], e["playerId"]))
    return pd.DataFrame(rows, columns=["half","sec","kind","team","x","y","id","player"])


def sb_rows(events, teams):
    rows = []
    for e in events:
        kind = e["type"]["name"].lower()
        if kind not in ("pass","shot") or e["period"] not in (1,2) or not e.get("location"):
            continue
        if kind == "pass" and e.get("pass", {}).get("type", {}).get("name") in {
                "Corner","Free Kick","Goal Kick","Throw-in","Kick Off"}:
            continue
        h,m,s = e["timestamp"].split(":")
        x,y = e["location"][:2]
        rows.append((e["period"],int(h)*3600+int(m)*60+float(s),kind,teams[country(e["team"]["name"])],
                     x*100/120,y*100/80,e["id"],e["player"]["id"]))
    return pd.DataFrame(rows, columns=["half","sec","kind","team","x","y","id","player"])


def pairs(w, s):
    """Fit only a clock offset and pitch convention per half, using anonymous geometry."""
    if w.empty or s.empty:
        return [], {}
    w = w.reset_index(drop=True)
    s = s.reset_index(drop=True)
    diff = s.sec.to_numpy()[None,:] - w.sec.to_numpy()[:,None]
    eligibility = (w.team.to_numpy()[:,None] == s.team.to_numpy()[None,:]) & (
        w.kind.to_numpy()[:,None] == s.kind.to_numpy()[None,:])
    candidates = []
    for flip in (False, True):
        xy = s[["x","y"]].to_numpy().copy()
        if flip:
            xy[:,1] = 100-xy[:,1]
        spatial = cdist(w[["x","y"]], xy)
        plausible = eligibility & (spatial < 5) & (abs(diff) < 45)
        if not plausible.any():
            continue
        bins = np.rint(diff[plausible]).astype(int)
        modal = Counter(bins).most_common(1)[0][0]
        center = np.median(diff[plausible & (abs(diff-modal) <= 1.5)])
        near = eligibility & (spatial <= 7) & (abs(diff-center) <= 2)
        cost = (spatial/7)**2 + ((diff-center)/2)**2
        cost[~near] = np.inf
        ii = np.arange(len(w))
        jj = cost.argmin(axis=1)
        valid = (cost.argmin(axis=0)[jj] == ii) & np.isfinite(cost[ii,jj])
        ii, jj = ii[valid], jj[valid]
        candidates.append((len(ii), -float(np.mean(cost[ii,jj])) if len(ii) else -np.inf,
                           flip, center, ii, jj))
    if not candidates:
        return [], {}
    _,_,flip, center, ii,jj = max(candidates, key=lambda t:t[:2])
    return [(w.iloc[i],s.iloc[j]) for i,j in zip(ii,jj)], {"flip_y": bool(flip),"offset_s":float(center)}


def tokens(value):
    value = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1),16)), value or "")
    txt = unicodedata.normalize("NFKD",value).encode("ascii","ignore").decode().lower()
    return tuple(re.findall("[a-z]+",txt))


def identity_map(players, team, sbteam):
    """Mutual unique, high-specificity roster name matches, independent of linked events."""
    wyids = [p["playerId"] for field in ("lineup","bench") for p in team["formation"][field]
             if p["playerId"] in players]
    sbids = [p["player_id"] for p in sbteam["lineup"]]
    if not wyids or not sbids:
        return {}
    scores = np.zeros((len(wyids),len(sbids)),int)
    for i,wid in enumerate(wyids):
        w = players[wid]
        full=tokens(w["firstName"]+" "+w["lastName"])
        last=tokens(w["lastName"])
        short=tokens(w["shortName"])
        first=tokens(w["firstName"])
        for j,row in enumerate(sbteam["lineup"]):
            names=[tokens(row.get(k,"")) for k in ("player_name","player_nickname")]
            if any(t and (t==full or t==short) for t in names):
                scores[i,j]=3
            elif any(t and first and last and t[0][0]==first[0][0] and
                     (" ".join(last) in " ".join(t) or (last[-1]==t[-1] and len(t[-1])>=3))
                     for t in names):
                scores[i,j]=2
    linked={}
    for i,row in enumerate(scores):
        j=row.argmax()
        if row[j]>=2 and (row==row[j]).sum()==1 and scores[:,j].max()==row[j] and (scores[:,j]==row[j]).sum()==1:
            linked[wyids[i]]=sbids[j]
    return linked


def run(raw, cache, out):
    wm = json.loads((raw / "matches/matches_World_Cup.json").read_text())
    players = {p["wyId"]:p for p in json.loads((raw/"entities/players.json").read_text())}
    ev = json.loads((raw / "events/events_World_Cup.json").read_text())
    bymatch = {}
    for e in ev:
        bymatch.setdefault(e["matchId"], []).append(e)
    teams = {r["wyId"]:country(r["name"]) for r in json.loads((raw/"entities/teams.json").read_text())}
    wm = {(r["dateutc"][:10],frozenset(teams[int(i)] for i in r["teamsData"])):r for r in wm}
    linked, reports = [], []
    for sm in payload(cache / "fixtures.json.gz"):
        sid = sm["match_id"]
        key = sm["match_date"],frozenset(country(sm[f"{v}_team"][f"{v}_team_name"]) for v in ("home","away"))
        wmatch = wm[key]
        wid = wmatch["wyId"]
        ids = {teams[int(t)]:int(t) for t in wmatch["teamsData"]}
        mapped = {}
        for sbteam in payload(cache/"lineups"/f"{sid}.json.gz"):
            wyteam=ids[country(sbteam["team_name"])]
            mapped.update(identity_map(players,wmatch["teamsData"][str(wyteam)],sbteam))
        identified=set(mapped.values())
        w, s = wy_rows(bymatch[wid]), sb_rows(payload(cache/"events"/f"{sid}.json.gz"),ids)
        for h in (1,2):
            ww, ss = w[w.half==h], s[s.half==h]
            matched, align = pairs(ww,ss)
            reports.append(dict(wy_match=wid,sb_match=sid,half=h,wy_events=len(ww),sb_events=len(ss),
                                linked=len(matched),**align))
            for a,b in matched:
                can_compare = a.player in mapped and b.player in identified
                xerr=a.x-b.x
                yerr=a.y-(100-b.y if align["flip_y"] else b.y)
                linked.append(dict(wy_match=wid,sb_match=sid,half=h,wy_event=a.id,sb_event=b.id,
                                   kind=a.kind,wy_player=a.player,sb_player=b.player,
                                   time_error=abs(b.sec-a.sec-align["offset_s"]),space_error=np.hypot(xerr,yerr),
                                   disagreement=(mapped[a.player]!=b.player) if can_compare else None))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(reports).to_csv(out/"wc_linkage.csv",index=False)
    pd.DataFrame(linked).to_parquet(out/"wc_linked_events.parquet",index=False)
    data=pd.DataFrame(linked)
    persisted=pd.read_parquet(out/"wc_linked_events.parquet")
    valid=data.disagreement.dropna().astype(int)
    assert valid.sum()==persisted.disagreement.dropna().astype(int).sum() and len(valid)==persisted.disagreement.notna().sum()
    summary=[]
    for name,mask in [("primary",np.ones(len(data),bool)),("tight",(data.time_error<=1)&(data.space_error<=3))]:
        sub=data[mask].dropna(subset=["disagreement"])
        per=sub.assign(disagreement=sub.disagreement.astype(int)).groupby("wy_match").disagreement.agg(["sum","count"]).to_numpy(float)
        assert per[:,0].sum()==sub.disagreement.astype(int).sum() and per[:,1].sum()==len(sub)
        sample=np.random.default_rng(92195).integers(0,len(per),(5000,len(per)))
        boot=per[sample].sum(1)
        summary.append(dict(rule=name,all_links=int(mask.sum()),identified=len(sub),
                            matches=len(per),disagreements=int(per[:,0].sum()),fraction=float(per[:,0].sum()/per[:,1].sum()),
                            lower=float(np.quantile(boot[:,0]/boot[:,1],.025)),
                            upper=float(np.quantile(boot[:,0]/boot[:,1],.975))))
    (out/"wc_summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch","score"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--wyscout", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "fetch":
        download(a.cache)
    else:
        run(a.wyscout, a.cache, a.out)

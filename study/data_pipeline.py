"""Normalize original provider events, announcements and fixtures, without model output."""
import argparse
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import ujson

ROOT = Path(__file__).resolve().parent
RELEASE = Path('/home/li/football/scene_regularity_release')
RAW = RELEASE/'data/raw'
sys.path.insert(0, str(RELEASE/'src'))
from event_schema import ACTION_OF, ACTIONS, goals_of_match

REV = '4b73468fc5b0f1950f9f66fada70ad3a4f9327cb'
NAMES = dict(eng='England', fra='France', ger='Germany', ita='Italy', esp='Spain')
NCONF = {'wy':dict(eng=114,fra=190,ger=153,ita=319,esp=315),
         'sb':dict(eng=190,fra=297,ita=320,esp=320)}
FIELDS = dict(fixtures='match_id date home_id away_id split',
              actions='match_id team_id player_id period sec seq mark x y z primary',
              roster='match_id team_id player_id role position start_period start_sec end_period end_sec',
              positions='match_id team_id player_id period sec position reason',
              subs='match_id team_id entrant outgoing period sec minute seq',
              reds='match_id team_id player_id period sec',
              goals='match_id team_id player_id period sec', halves='match_id period end_sec')
END = (3, 0.0)
RESTARTS = {'Free Kick', 'Throw-in', 'Corner', 'Goal Kick', 'Kick Off'}


def load(path):
    with (gzip.open(path, 'rb') if str(path).endswith('.gz') else open(path, 'rb')) as f:
        return ujson.loads(f.read())


def split(provider, league, date):
    if (provider,league)==('wy','eng'):
        return ('warmup' if date <= '2017-10-21' else 'cal' if date <= '2017-12-27'
                else 'dev' if date <= '2018-02-10' else 'confirm')
    if (provider=='wy' and league in ('fra','ger')) or (provider=='sb' and league=='eng'):
        year='2017' if provider=='wy' else '2015'
        return ('warmup' if date < year+'-10-01' else 'cal' if date < year+'-12-01'
                else 'dev' if date<=year+'-12-31' else 'confirm')
    return 'warmup' if date < ('2017' if provider=='wy' else '2015')+'-10-01' else 'confirm'


def sb_folder(league):
    return ROOT/'raw'/REV/league


def make_fixtures(provider,league):
    rows = []
    if provider=='wy':
        for m in load(RAW/'matches'/f'matches_{NAMES[league]}.json'):
            side={v['side']:int(t) for t,v in m['teamsData'].items()}
            rows.append((m['wyId'],m['dateutc'][:10],side['home'],side['away']))
    else:
        for m in load(sb_folder(league)/'fixtures.json.gz'):
            rows.append((m['match_id'],m['match_date'],m['home_team']['home_team_id'],m['away_team']['away_team_id']))
    frame=pd.DataFrame([(*r,split(provider,league,r[1])) for r in rows],columns=FIELDS['fixtures'].split())
    assert (frame.split=='confirm').sum()==NCONF[provider][league]
    assert frame.match_id.is_unique
    return frame.sort_values(['date','match_id']).reset_index(drop=True)


def zone(x,y):
    return 3*min(int(x*3/100),2)+min(int(y*3/100),2)


def wy_sub_clock(minute):
    period=1 if minute<45 else 2
    return period,float((minute+1)*60-(period-1)*2700)


def wyscout(league,rows,qa):
    name=NAMES[league]
    roles={p['wyId']:p['role']['code2'] for p in load(RAW/'entities/players.json')}
    cfg=load(RELEASE/'configs/data'/f'{name}_nontest.json')
    go={r['event_id']:r['scorer_team'] for r in cfg['goal_overrides']}
    ca={r['event_id'] for r in cfg['card_overrides']}
    grouped=defaultdict(list)
    for e in load(RAW/'events'/f'events_{name}.json'):
        if e['matchPeriod'] in ('1H','2H'):
            grouped[e['matchId']].append(e)
    for m in load(RAW/'matches'/f'matches_{name}.json'):
        mid=m['wyId']
        events=sorted(grouped.pop(mid),key=lambda e:(e['matchPeriod'],e['eventSec']))
        teams={v['side']:int(k) for k,v in m['teamsData'].items()}
        goals=dict(goals_of_match(events,teams['home'],teams['away'],go))
        qa['fixtures_goal_tally_mismatch']+=int(any(
            sum(t==int(k) for t in goals.values())!=v['score'] for k,v in m['teamsData'].items()))
        card={}
        ends=defaultdict(lambda:2700.)
        for i,e in enumerate(events):
            team,pid,p,t=e['teamId'],e['playerId'],int(e['matchPeriod'][0]),e['eventSec']
            ends[p]=max(ends[p],t)
            if i in goals:
                rows['goals'].append((mid,goals[i],pid,p,t))
            if any(a['id'] in {1701,1703} for a in e['tags']) or e['id'] in ca:
                if pid and (team,pid) not in card:
                    card[team,pid]=(p,t)
                    rows['reds'].append((mid,team,pid,p,t))
            mark=ACTION_OF.get((e['eventName'],e['subEventName']))
            if mark is None:
                continue
            if not pid:
                qa['missing_actor_excluded']+=1
                continue
            pos=e['positions'][0]
            x,y=pos['x'],pos['y']
            if not (0<=x<=100 and 0<=y<=100):
                qa['clipped_pitch_coordinates']+=1
                x,y=np.clip([x,y],0,100).tolist()
            rows['actions'].append((mid,team,pid,p,t,i+1,mark,x,y,zone(x,y),True))
        for p,t in ends.items():
            rows['halves'].append((mid,p,t))
        for k,v in m['teamsData'].items():
            team=int(k)
            changes=v['formation']['substitutions']
            changes=changes if isinstance(changes,list) else []
            outgoing,entrants={},{}
            for ch in changes:
                incoming,off,mn=ch['playerIn'],ch['playerOut'],int(ch['minute'])
                p,t=wy_sub_clock(mn)
                outgoing[off]=(p,t)
                if incoming:
                    entrants[incoming]=(p,t)
                else:
                    qa['unidentified_sub_entrants']+=1
                rows['subs'].append((mid,team,incoming,off,p,t,mn,-1))
            starters={s['playerId'] for s in v['formation']['lineup']}
            for pid in starters | entrants.keys():
                start=(1,0.) if pid in starters else entrants[pid]
                end=min(outgoing.get(pid,END),card.get((team,pid),END))
                if end<=start:
                    qa['nonpositive_spells_excluded']+=1
                    continue
                rows['roster'].append((mid,team,pid,roles.get(pid,'UNK'),0,*start,*end))


def coarse(pos):
    if pos==1: return 'GK'
    if 2<=pos<=8: return 'DF'
    if pos in (17,21,22,23,24,25): return 'FW'
    if 9<=pos<=20: return 'MD'
    return 'UNK'


def sb_mark(e):
    name=e['type']['name']
    if name=='Pass':
        p=e['pass']
        if p.get('type',{}).get('name') in RESTARTS: return None
        if p.get('cross'): return 'cross'
        if p.get('through_ball') or p.get('technique',{}).get('name')=='Through Ball': return 'through_ball'
        if p.get('body_part',{}).get('name')=='Head': return 'head_pass'
        if p.get('height',{}).get('name')=='High Pass': return 'long_pass'
        return 'short_pass'
    if name=='Shot':
        return 'shot' if e['shot']['type']['name']=='Open Play' else None
    return {'Dribble':'take_on','Clearance':'clearance','Miscontrol':'touch','Carry':'carry'}.get(name)


def sb_time(e):
    h,m,s=e['timestamp'].split(':')
    return int(h)*3600+int(m)*60+float(s)


def statsbomb(league,fixtures,rows,qa):
    history=defaultdict(Counter)
    root=sb_folder(league)
    for date,games in fixtures.groupby('date',sort=True):
        day=defaultdict(Counter)
        for f in games.itertuples():
            mid=f.match_id
            active,attrs,off={}, {},set()
            reds=set()
            xi=Counter()
            ends={}
            events=load(root/'events'/f'{mid}.json.gz')
            assert all(a['index']<b['index'] for a,b in zip(events,events[1:])),mid
            def close(key,end):
                start=active.pop(key,None)
                if start is not None and end>start:
                    rows['roster'].append((mid,*key,*attrs[key],*start,*end))
            for e in events:
                p=e['period']
                if p not in (1,2): continue
                team,pid,seq=e['team']['id'],e.get('player',{}).get('id',0),e['index']
                key=team,pid
                name=e['type']['name']
                t=sb_time(e)
                if name in ('Starting XI','Tactical Shift'):
                    reason='start' if name=='Starting XI' else 'shift'
                    if reason=='start': xi[team]+=1
                    for v in e['tactics']['lineup']:
                        who,pos=v['player']['id'],v['position']['id']
                        rows['positions'].append((mid,team,who,p,t,pos,reason))
                        if reason=='start':
                            k=team,who
                            assert k not in active
                            active[k]=(1,0.)
                            attrs[k]=(coarse(pos),pos)
                if name=='Substitution':
                    who=e['substitution']['replacement']['id']
                    k=team,who
                    rows['subs'].append((mid,team,who,pid,p,t,e['minute'],seq))
                    if key not in active and key not in off:
                        qa['unmatched_sub_out']+=1
                    close(key,(p,t))
                    off.discard(key)
                    if k in active:
                        qa['entrant_already_active']+=1
                        close(k,(p,t))
                    active[k]=(p,t)
                    hist=history[who]
                    role=min(hist,key=lambda r:(-hist[r],r)) if hist else 'UNK'
                    attrs[k]=(role,0)
                if name=='Player Off' and key in active:
                    close(key,(p,t))
                    off.add(key)
                if name=='Player On' and key in off and key not in reds:
                    active[key]=(p,t)
                    off.discard(key)
                if any(e.get(field,{}).get('card',{}).get('name') in ('Red Card','Second Yellow')
                       for field in ('bad_behaviour','foul_committed')) and pid:
                    rows['reds'].append((mid,team,pid,p,t))
                    close(key,(p,t))
                    off.discard(key)
                    reds.add(key)
                if name=='Half End':
                    ends[p]=max(ends.get(p,0),t)
                if name=='Own Goal For' or (name=='Shot' and e['shot']['outcome']['name']=='Goal'):
                    rows['goals'].append((mid,team,pid,p,t))
                mark=sb_mark(e)
                if mark is None: continue
                if not pid or 'location' not in e:
                    qa['missing_actor_location_excluded']+=1
                    continue
                x,y=e['location'][:2]
                if not (0<=x<=120 and 0<=y<=80):
                    qa['clipped_pitch_coordinates']+=1
                    x,y=float(np.clip(x,0,120)),float(np.clip(y,0,80))
                x,y=x*100/120,y*100/80
                rows['actions'].append((mid,team,pid,p,t,seq,mark,x,y,zone(x,y),mark!='carry'))
                if mark!='carry' and 'position' in e:
                    day[pid][coarse(e['position']['id'])]+=1
            assert xi=={f.home_id:1,f.away_id:1} and set(ends)=={1,2},(mid,xi,ends)
            for key in list(active): close(key,END)
            for p,t in ends.items(): rows['halves'].append((mid,p,t))
        for pid,cnt in day.items(): history[pid].update(cnt)


def main(provider,league,manifest_only=False):
    out=ROOT/'data'/f'{provider}_{league}'
    out.mkdir(parents=True,exist_ok=True)
    fixtures=make_fixtures(provider,league)
    manifest=ROOT/'manifests'
    manifest.mkdir(exist_ok=True)
    (manifest/f'{provider}_{league}.json').write_text(fixtures.to_json(orient='records',indent=1)+'\n')
    fixtures.to_parquet(out/'fixtures.parquet',index=False)
    if manifest_only: return
    rows=defaultdict(list)
    qa=Counter()
    if provider=='wy': wyscout(league,rows,qa)
    else: statsbomb(league,fixtures,rows,qa)
    audit={'fixtures':len(fixtures),'splits':dict((k,int(v)) for k,v in fixtures.split.value_counts().items())}
    for table,fields in FIELDS.items():
        if table=='fixtures': continue
        df=pd.DataFrame.from_records(rows.pop(table,[]),columns=fields.split())
        if table=='actions':
            selected=df[df.primary]
            audit['primary_mark_counts']=selected.mark.value_counts().to_dict()
            audit['primary_zone_counts']=selected.z.value_counts().sort_index().to_dict()
        if table=='subs':
            ids=fixtures.loc[fixtures.split=='confirm','match_id']
            audit['confirm_subs_46_85']=int((df.match_id.isin(ids)&df.minute.between(46,85)).sum())
        audit[table]=len(df)
        part=out/(table+'.part')
        df.to_parquet(part,index=False)
        part.replace(out/(table+'.parquet'))
    audit['qa']=dict(qa)
    (out/'conversion_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(provider,league,audit,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('provider',choices=['wy','sb'])
    p.add_argument('league',choices=NAMES)
    p.add_argument('--manifest-only',action='store_true')
    a=p.parse_args()
    main(a.provider,a.league,a.manifest_only)

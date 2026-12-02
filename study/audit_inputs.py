"""Check raw-to-panel conservation, provider definitions, competition-clock and source integrity."""
from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd

from data_pipeline import ROOT, NCONF, RELEASE, load, sb_folder


def percent_counts(counts):
    return {str(k):round(100*v/sum(counts.values()),4) for k,v in sorted(counts.items())}


def provider_census():
    result={'providers':{},'leagues':{}}
    for provider,leagues in NCONF.items():
        marks,zones=Counter(),Counter()
        for league,confirm_n in leagues.items():
            name=f'{provider}_{league}'
            path=ROOT/'data'/name
            fixture=pd.read_parquet(path/'fixtures.parquet')
            audit=load(path/'conversion_audit.json')
            marks.update(audit['primary_mark_counts'])
            zones.update(audit['primary_zone_counts'])
            a=pd.read_parquet(path/'actions.parquet')
            a=a[a.primary]
            assert ((a.x.between(0,100)) & (a.y.between(0,100)) & (a.z.between(0,8))).all()
            assert not a.duplicated(['match_id','seq']).any()
            issued=(a.sec//900).astype(int)
            evaluated=a[issued.isin([1,2])].copy()
            evaluated['minute']=(evaluated.period-1)*45+(evaluated.sec//900)*15
            count=evaluated.groupby(['match_id','team_id','minute']).size()
            p=np.load(path/'panel.npz',allow_pickle=False)
            index=pd.MultiIndex.from_arrays([p['match_id'],p['team_id'],p['minute']])
            np.testing.assert_array_equal(count.reindex(index,fill_value=0),p['y'].sum((1,2)))
            assert np.allclose(p['base_share'].sum(1),1)
            assert np.all(p['y'][~p['active']]==0)
            assert np.all((p['seq_age']<0)|(p['seq_age']>=2-1e-4))
            r=pd.read_parquet(path/'roster.parquet')
            assert (r.start_period.between(1,2)&r.end_period.between(1,3)).all()
            for (_,_,_),spells in r.groupby(['match_id','team_id','player_id'],sort=False):
                time=sorted(zip(zip(spells.start_period,spells.start_sec),zip(spells.end_period,spells.end_sec)))
                assert all(start<end for start,end in time)
                assert all(e<=s for (_,e),(s,_) in zip(time,time[1:]))
            club=r[r.start_sec.eq(0)&r.start_period.eq(1)]
            complete=club.groupby(['match_id','team_id']).size()
            sub=pd.read_parquet(path/'subs.parquet')
            orientation={}
            if provider=='sb':
                starts=pd.read_parquet(path/'positions.parquet').query("reason=='start'")
                assert len(starts.groupby(['match_id','team_id']))==2*len(fixture)
                preconfirm=fixture.loc[fixture.split!='confirm','match_id']
                anchors=starts[starts.position.isin([1,2,6])]
                xy=a.loc[a.match_id.isin(preconfirm)].merge(
                    anchors[['match_id','team_id','player_id','position']],on=['match_id','team_id','player_id'])
                avg=xy.groupby('position')[['x','y']].mean()
                orientation=dict(goalkeeper_x=float(avg.loc[1,'x']),rightback_y=float(avg.loc[2,'y']),
                                 leftback_y=float(avg.loc[6,'y']))
                assert orientation['goalkeeper_x']<33 and orientation['leftback_y']<orientation['rightback_y']
                goals=pd.read_parquet(path/'goals.parquet').groupby(['match_id','team_id']).size()
                for match in load(sb_folder(league)/'fixtures.json.gz'):
                    for side in ('home','away'):
                        assert goals.get((match['match_id'],match[side+'_team'][side+'_team_id']),0)==match[side+'_score']
            else:
                assert audit['qa']['fixtures_goal_tally_mismatch']==0
            # Red cards and temporary injuries may close the outgoing spell before replacement.
            starts={(x.match_id,x.team_id,x.player_id,x.start_period,x.start_sec) for x in r.itertuples()}
            ends={(x.match_id,x.team_id,x.player_id,x.end_period,x.end_sec) for x in r.itertuples()}
            missing_in=sum(x.entrant>0 and (x.match_id,x.team_id,x.entrant,x.period,x.sec) not in starts for x in sub.itertuples())
            missing_out=sum((x.match_id,x.team_id,x.outgoing,x.period,x.sec) not in ends for x in sub.itertuples())
            ca=fixture[fixture.split=='confirm']
            assert len(ca)==confirm_n
            info=dict(preconfirmation_position_check_percent=orientation,fixtures=len(fixture),split=fixture.split.value_counts().to_dict(),
                      windows=int(len(index)),target_actions=int(p['y'].sum()),
                      starts_by_number_of_players={str(k):int(v) for k,v in complete.value_counts().items()},
                      raw_subs_46_85_confirm=audit['confirm_subs_46_85'],
                      substitution_entries_with_unknown_player=int((sub.entrant==0).sum()),
                      substitution_known_entries_without_matching_spell=missing_in,
                      substitution_exits_without_exact_matching_spell=missing_out,
                      manifest_sha256=hashlib.sha256((ROOT/'manifests'/f'{name}.json').read_bytes()).hexdigest())
            if provider=='wy':
                uri=RELEASE/'configs/manifests'/f'{dict(eng="England",fra="France",ger="Germany",ita="Italy",esp="Spain")[league]}_test.json'
                old={x['match_id'] for x in load(uri)}
                info['earlier_project_sealed_overlap']=len(old.intersection(ca.match_id))
                assert info['earlier_project_sealed_overlap']==len(old)
            result['leagues'][name]=info
        result['providers'][provider]=dict(primary_mark_percent=percent_counts(marks),
                                           primary_zone_percent=percent_counts(zones),actions=sum(marks.values()))
    for key in ('primary_mark_percent','primary_zone_percent'):
        a=result['providers']['wy'][key]
        b=result['providers']['sb'][key]
        result[key+'_total_variation']=round(sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys())/200,5)
    return result


if __name__=='__main__':
    dest=ROOT/'results'/'data_audit.json'
    dest.parent.mkdir(exist_ok=True,parents=True)
    data=provider_census()
    dest.write_text(json.dumps(data,indent=2)+'\n')
    print(dest,flush=True)

"""Rebuild entry-time features after deleting all inputs delivered later.

Use English development fixtures only. Replay targets are necessarily empty.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from subshift_panel import History, active, build, counts, tables, team_subs
from subshift import PREFIXES,score_sub


def replay(dir_, provider, stop):
    fixtures, sources=tables(dir_,stop)
    fs=fixtures[fixtures.date==fixtures.date.max()]
    assert dir_.name == ('sb_eng' if provider == 'sb' else 'wy_eng')
    hist=History()
    for mid in fixtures[fixtures.date<fs.date.iloc[0]].match_id:
        a=sources['actions'][0][mid]
        a=a[a.is_pass]
        for (team,p,role,pos),h in a.groupby(['team_id','player_id','role','position'],dropna=False,sort=False):
            hist.add(team,p,role,pos,counts(h.z))
    report=dict(fixtures=len(fs),substitutions=0,view_forecasts=0,matched=0,future_batches=0,actions=0)
    for mid in fs.match_id:
        e,r,p,s=[sources[k][0].get(mid,sources[k][1]) for k in ('actions','roster','positions','subs')]
        for team,ro in r.groupby('team_id'):
            ev=e[(e.team_id==team) & e.is_pass].sort_values(['period','t','seq'])
            po=p[p.team_id==team]
            su=s[s.team_id==team]
            day=str(fs.date.iloc[0])
            full=team_subs(dir_.name,provider,team,day,mid,hist,ev,ro,po,su)
            for sub in su.itertuples():
                if sub.period != 2 or not 46<=sub.m<=85: continue
                if provider == 'sb':
                    hist_ev=ev[ev.seq<sub.seq]
                    before=su[su.seq<=sub.seq]
                    visible=((po.source=='strict') & (po.seq<=sub.seq)) | ((po.source=='archive') & (
                        (po.period<2)|((po.period==2) & (po.t<=sub.t))))
                    before_pos=po[visible]
                    observed=ro[ro.start_seq<=sub.seq].copy()
                    observed.loc[observed.end_seq>sub.seq,'end_seq']=10**9
                    actual=ev[(ev.player_id==sub.entrant)&(ev.seq>sub.seq)&(ev.period==2)&
                              (ev.t>=sub.t)&(ev.t<sub.t+900)].sort_values('seq')
                    report['future_batches'] += int(any((su.t==sub.t)&(su.seq>sub.seq)))
                else:
                    hist_ev=ev[(ev.period==1)|(ev.t<sub.t)]
                    before=su[su.m<=sub.m]
                    before_pos=po
                    observed=ro[ro.start_t<=sub.t].copy()
                    observed.loc[observed.end_t>sub.t,'end_t']=np.inf
                    actual=ev[(ev.player_id==sub.entrant)&(ev.period==2)&(ev.t>=sub.t)&(ev.t<sub.t+900)]
                # Historical calls for earlier entries need roster identities too. Erasing
                # end markers is safe after the current cutoff for all earlier entries.
                truncated=team_subs(dir_.name,provider,team,day,mid,hist,hist_ev,observed,before_pos,before)
                original={r['view']:r for r in full if r['entrant']==sub.entrant}
                partial={r['view']:r for r in truncated if r['entrant']==sub.entrant}
                assert original.keys()==partial.keys()
                report['substitutions']+=1
                report['actions']+=len(actual)
                for view,record in original.items():
                    other=partial[view]
                    for key in ('own','out','live','peer_pre','peer_live','same_role','strict_coverage','archive_coverage'):
                        np.testing.assert_array_equal(record[key],other[key])
                    np.testing.assert_array_equal(record['zones'],actual.z)
                    assert not len(other['zones'])
                    report['view_forecasts']+=1
                    report['matched']+=int(record['peer_pre'] is not None)
    assert report['substitutions']>0
    return report


def compare_prefix(data, model, dates):
    f,_,_=build(data,'sb','pass',*dates)
    cfg=json.loads(model.read_text())['sub']
    records=pd.concat(score_sub(f,cfg))
    base=records[(records.view=='strict') & (records.scope=='all') & (records.model=='C')]
    reference=f[f.view=='strict']
    for k in PREFIXES:
        got=base[base.k==k].set_index('match_id')
        counts_by_game=reference.groupby('match_id')['zones'].agg(
           actions=lambda s:sum(max(0,len(v)-k) for v in s),eligible=lambda s:sum(len(v)>=k for v in s))
        expected=counts_by_game[counts_by_game.eligible>0].sort_index()
        pd.testing.assert_frame_equal(got[['actions','eligible']].sort_index().astype(int),expected)
    # Same expected player-level support in each view regardless of availability.
    g=records[(records.model=='C')&(records.k==0)].pivot(index=['scope','match_id'],columns='view',values='actions')
    assert bool(g.eq(g.coarse,axis=0).all().all())
    return dict(matches=reference.match_id.nunique(),substitutions=len(reference),prefixes=list(PREFIXES),
                strict_role_cases=reference.strict_coverage.value_counts().to_dict(),
                archive_role_cases=reference.archive_coverage.value_counts().to_dict())


def clock_edges():
    # Two substitutions share a clock time. Player 2 is eligible as a placebo
    # at seq 10, although a substitution at seq 11 will remove him.
    roster=pd.DataFrame([(1,'DF',0,3600,1,2,1,10),(2,'DF',0,3600,1,2,1,11),
                         (4,'DF',3600,5400,2,2,10,20),(5,'DF',3600,5400,2,2,11,20)],
            columns='player_id role start_t end_t start_period end_period start_seq end_seq'.split())
    swaps=pd.DataFrame([(4,1,3600,60,10,2),(5,2,3600,60,11,2)],
                  columns='entrant outgoing t m seq period'.split())
    positions=pd.DataFrame([(1,0,1,1,'L','strict','start'),(4,3600,11,2,'R','strict','shift')],
                      columns='player_id t seq period position source reason'.split())
    actions=pd.DataFrame([(1,3600,9,2,0),(4,3600,12,2,8),(4,4500,15,2,5)],
                      columns='player_id t seq period z'.split())
    [row]=[x for x in team_subs('synthetic','sb',1,'2016-01-01',1,History(),actions,roster,positions,swaps)
           if x['entrant']==4 and x['view']=='strict']
    assert row['peer_pre'] is not None and row['strict_coverage']=='out_only'
    assert row['zones'].tolist()==[8] and row['live'][0]==1
    # Halftime players switch at period two 45:00. They must never be treated
    # as active at a first-half 47:00 query.
    periods=pd.DataFrame([(21,1,0,2,2700),(22,2,2700,2,5400)],
        columns='player_id start_period start_t end_period end_t'.split())
    assert set(active(periods,2820,period=1).player_id)=={21}
    assert set(active(periods,2700,period=2).player_id)=={22}
    return 'passed'


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--sb-model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    # These dates are in each dataset's English parameter-development block.
    result=dict(clock_edges=clock_edges(),wys=replay(a.data/'wy_eng','wy','2017-10-15'),
                sb=replay(a.data/'sb_eng','sb','2015-12-27'),
                denominators=compare_prefix(a.data/'sb_eng',a.sb_model,('2016-01-09','2016-01-14')))
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

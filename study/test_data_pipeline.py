from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_pipeline import FIELDS, sb_mark, split, wy_sub_clock
from panels import Game, History, window


def synthetic(actions):
    r=pd.DataFrame([(1,10,11,'MD',0,1,0.,2,910.),(1,10,12,'DF',0,2,910.,3,0.),
                    (1,20,21,'GK',0,1,0.,3,0.)],columns=FIELDS['roster'].split())
    a=pd.DataFrame([(1,10,who,p,s,k,'short_pass',10.,float(10+z*10),z,True)
                    for k,(who,p,s,z) in enumerate(actions)],columns=FIELDS['actions'].split())
    halves=pd.DataFrame([(1,1,2800.),(1,2,2800.)],columns=FIELDS['halves'].split())
    return Game(SimpleNamespace(match_id=1,home_id=10,away_id=20,date='2000-01-01',split='cal'),a,r,halves)


def test_half_clock_strict_embargo_other_and_future_perturbation():
    observed=[(11,1,898.,1),(11,1,2760.,2),(11,2,897.99,3),(11,2,898.,4)]
    future=[(11,2,900.,1),(12,2,925.,1),(12,2,1800.,0)]
    g=synthetic(observed+future)
    h=History()
    row=window(g,h,10,60)
    assert row['players'][0]==11
    assert row['seen'][0].sum()==3
    np.testing.assert_array_equal(row['seen'][0],[0,1,1,1,0,0,0,0,0])
    assert row['recent'][0,3]==1 and row['recent'].sum()==1
    assert row['y'][0,1]==1 and row['y'][-1,1]==1 and row['y'].sum()==2
    mutated=window(synthetic(observed+[(12,2,970.,8)]),h,10,60)
    for field in set(row)-{'y'}:
        np.testing.assert_array_equal(row[field],mutated[field],err_msg=field)
    assert not np.array_equal(row['y'],mutated['y'])
    no_added=window(g,h,10,60,include_added=False)
    assert no_added['seen'].sum()==row['seen'].sum()-1
    np.testing.assert_array_equal(row['seen'],window(g,h,10,60)['seen'])


def test_same_date_profiles_staged_until_all_games_end():
    g=synthetic([(11,1,100.,1),(11,2,910.,2),(12,2,930.,2)])
    h=History()
    first=window(g,h,10,15)
    # Reading two games on one calendar day has no effect on the running totals.
    pending=g.records()+g.records()
    same_day=window(g,h,10,15)
    assert first['prior_games'][0]==same_day['prior_games'][0]==0
    h.update(pending,[])
    next_day=window(g,h,10,15)
    assert next_day['prior_games'][0]==2 and next_day['history_counts'][0].sum()==4


def test_clock_and_taxonomy_boundaries():
    assert wy_sub_clock(44)==(1,2700.) and wy_sub_clock(45)==(2,60.)
    assert split('wy','eng','2018-02-10')=='dev' and split('wy','eng','2018-02-11')=='confirm'
    assert sb_mark({'type':{'name':'Ball Receipt*'}}) is None
    assert sb_mark({'type':{'name':'Carry'}})=='carry'
    assert sb_mark({'type':{'name':'Pass'},'pass':{'type':{'name':'Throw-in'}}}) is None
    assert sb_mark({'type':{'name':'Pass'},'pass':{'cross':True,'height':{'name':'High Pass'}}})=='cross'
    assert sb_mark({'type':{'name':'Shot'},'shot':{'type':{'name':'Penalty'}}}) is None

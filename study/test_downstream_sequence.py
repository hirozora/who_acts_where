"""Regression checks for anonymous event linkage, attribution and the rollout law."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from downstream import BINS, PARENT, corruption, metrics, six
from sequence_models import rollout
from wc_alignment import identity_map,pairs


def test_m8_exact_count_marginals():
    anchor=np.ones((2,12,9))/(12*9)
    records=torch.tensor([[[0,3,5,.1]],[[-1,0,0,0]]],dtype=torch.float32)
    b={'seen':torch.ones((2,12,9)), 'records':records}
    pars={'zone_ratio':np.ones((9,9)).tolist(),'repeat_ratio':1.,
          'count':[np.log(5),0,np.log(2)]}
    np.testing.assert_allclose(rollout(anchor,b,pars,1.),anchor,atol=1e-10)
    pars['repeat_ratio']=2.
    p=rollout(anchor,b,pars,1.)
    assert np.isfinite(p).all() and p[0,5,:].sum()>1/12
    np.testing.assert_allclose(p[1],anchor[1],atol=1e-10)


def test_corruption_excludes_reported_actor_and_keeps_prevalence():
    rng=np.random.default_rng(1)
    original=np.tile([0,1,2],5000)
    roles=np.array(["DF","DF","GK"])
    data=corruption(rng,original,roles)
    reported,bad,ok=data["teammate"]
    assert ((reported!=original)==bad).all() and ok.all() and .04<bad.mean()<.06
    reported,bad,ok=data["same_role"]
    assert ((reported[ok]!=original[ok])==bad[ok]).all()
    assert (roles[reported]==roles[original]).all() and not ok[original==2].any()


def test_nested_grid_and_tied_ranking():
    x=np.arange(101); y=x[::-1]
    np.testing.assert_array_equal(PARENT[six(x,y)],3*np.minimum(x*3//100,2)+np.minimum(y*3//100,2))
    pos=np.zeros((1,BINS))
    neg=pos.copy()
    pos[0,[2,7]]=1
    neg[0,[1,2,8]]=1
    np.testing.assert_allclose(metrics(neg,pos)[0,0],roc_auc_score([1,1,0,0,0],[2,7,1,2,8]))


def test_event_linkage_blind_to_actors():
    w=pd.DataFrame(dict(half=[1]*3,sec=[11,19,103],kind=['pass']*3,team=[2]*3,
                        x=[80,12,92],y=[13,25,40],id=[11,12,13],player=[10,11,12]))
    s=w.copy()
    s.sec+=3
    s.player=[202,203,204]
    a,_=pairs(w,s)
    s.player=[501,502,503]
    b,_=pairs(w,s)
    assert [(x.id,y.id) for x,y in a]==[(x.id,y.id) for x,y in b]==[(11,11),(12,12),(13,13)]
    players={1:dict(firstName="Luís",lastName="García",shortName="L. García")}
    team={"formation":{"lineup":[{"playerId":1}],"bench":[]}}
    sb={"lineup":[dict(player_id=83,player_name="Luis Garcia",player_nickname=None)]}
    assert identity_map(players,team,sb)=={1:83}
    sb['lineup'].append(dict(player_id=54,player_name="Luis Garcia",player_nickname=None))
    assert identity_map(players,team,sb)=={}

import numpy as np

from core import hit_credit, ipf, lane_model, fit_lane, score_rows


def test_ipf_margins_odds_and_outsider():
    rng=np.random.default_rng(42)
    base=rng.random((5,12,9)); anchor=rng.random((5,12,9))
    base[:,3]=anchor[:,3]=0
    base/=base.sum((1,2),keepdims=True); anchor/=anchor.sum((1,2),keepdims=True)
    scaled=ipf(base,anchor)
    np.testing.assert_allclose(scaled.sum(1),anchor.sum(1),atol=1e-10)
    np.testing.assert_allclose(scaled.sum(2),anchor.sum(2),atol=1e-10)
    np.testing.assert_array_equal(scaled[:,-1],anchor[:,-1])
    def odds(t): return t[:,0,1]*t[:,1,0]/(t[:,0,0]*t[:,1,1])
    np.testing.assert_allclose(odds(base),odds(scaled))


def test_tie_and_nll_decomposition():
    p=np.full((1,12,9),1/108.)
    mask=np.ones((1,12),bool); mask[:,-1]=False
    y=np.zeros_like(p); y[0,0,0]=3; y[0,-1,0]=2
    np.testing.assert_allclose(hit_credit(p,y,mask[...,None]),3*5/99)
    batch=dict(y=y,active=np.ones_like(mask),match_id=[1],date=['2020-01-01'],team_id=[2],minute=[15])
    r=score_rows(batch,{'M1':p},'eng').iloc[0]
    np.testing.assert_allclose([r.actor,r.zone,r.joint],5*np.log([12.,9.,108.]))


def test_zero_count_gate_and_mlp_both_preserve_prior():
    x=np.ones((2,3,19)); a=np.array([[.2,.3,.5],[.1,.8,.1]])
    for kind,length in [('gate',19),('mlp',179)]:
        logits,_=lane_model(x,a,np.zeros_like(a),np.ones(length),kind)
        raw=np.exp(logits)
        np.testing.assert_allclose(raw/raw.sum(-1,keepdims=True),a)


def test_float32_padding_has_zero_loss():
    p=np.zeros((1,12,9),np.float32); p[:,1:]=1/99.
    active=p.sum(-1)>0; y=np.zeros_like(p); y[0,2,3]=1
    batch=dict(y=y,active=active,match_id=[8],date=['2020-01-01'],team_id=[3],minute=[75])
    r=score_rows(batch,{'M7':p},'eng').iloc[0]
    np.testing.assert_allclose(r.joint,np.log(99),rtol=1e-6)

"""Synthetic controls for fixed-mean counts, role proxies and alternative roster clocks."""
import numpy as np
import pandas as pd
from scipy.stats import betabinom, dirichlet_multinomial, multinomial, nbinom

from diagnostics import allocation, alternative_roster, limits, side_base


def test_likelihoods():
    y=np.array([[[0,3,2,0]],[[1,1,0,2]]])
    p=np.array([[[0,.6,.4,0]],[[.25,.25,.25,.25]]])
    k=17.
    for i in range(2):
        usable=p[i].ravel()>0
        counts=y[i].ravel()[usable]
        mean=p[i].ravel()[usable]
        n=counts.sum()
        assert np.isclose(allocation(y,p,1/(k+1))[i],-dirichlet_multinomial.logpmf(counts,k*mean,n))
        assert np.isclose(allocation(y,p,0)[i],-multinomial.logpmf(counts,n,mean))


def test_count_interval():
    mu,rho,k,q=30.,.02,11.,.32
    n=np.arange(int(nbinom.ppf(1-1e-12,k,k/(k+mu)))+1)
    mass=nbinom.pmf(n,k,k/(k+mu))
    conc=(1-rho)/rho
    support=np.arange(n[-1]+1)
    pmf=betabinom.pmf(support[:,None],n,conc*q,conc*(1-q))@mass
    np.testing.assert_array_equal(limits(mu,k,q,rho)[1],np.searchsorted(np.cumsum(pmf),[.1,.9]))


def test_side_and_clocks():
    p=np.full((1,2,9),1/9)
    rest=np.zeros_like(p)
    rest[0,0,2]=5
    s=side_base(p,rest,[2.,3.])
    assert s[0,0,2]>s[0,0,0] and np.allclose(s[0,1],p[0,1])
    r=pd.DataFrame([(1,40,1,0,2,600),(1,50,2,600,3,0)],columns='team_id player_id start_period start_sec end_period end_sec'.split())
    sub=pd.DataFrame([(1,50,40,2,600,54,-1)],columns='team_id entrant outgoing period sec minute seq'.split())
    e=pd.DataFrame([(1,50,2,655,15)],columns='team_id player_id period sec seq'.split())
    a=alternative_roster(r,sub,e,'minute')
    b=alternative_roster(r,sub,e,'first_observation')
    assert (a.iloc[0].end_sec,a.iloc[1].start_sec)==(540,540)
    assert (b.iloc[0].end_sec,b.iloc[1].start_sec)==(655,655)
    b=alternative_roster(r,sub,e.iloc[:0],'first_observation')
    assert len(b)==1 and b.iloc[0].end_period==3


if __name__=='__main__':
    test_likelihoods()
    test_count_interval()
    test_side_and_clocks()

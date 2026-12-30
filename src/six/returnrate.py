"""Bayesian mixture over possible segment starts. All updates use requests through i."""
from functools import lru_cache
import numpy as np
from numba import njit
from ..domains import stream
@njit(cache=True,nogil=True)
def tracker(trace,hazard,prior):
    n=len(trace);K=8
    # Modal bounded filtering. At every arrival add one reset hypothesis with a symmetric prior.
    freq=np.zeros((K+1,96),np.int64)
    age=np.zeros(K+1,np.int64)
    post=np.zeros(K+1);post[0]=1.
    profile=np.empty((n,96))
    r=1
    for i in range(n):
        k=trace[i]
        for z in range(r):
            post[z]*=(1.-hazard)*(freq[z,k]+prior)/(age[z]+96*prior)
            freq[z,k]+=1;age[z]+=1
        post[r]=hazard/96
        age[r]=1;freq[r,:]=0;freq[r,k]=1
        if r==K:
            w=np.argmin(post)
            if w<r:
                freq[w,:]=freq[r,:];age[w]=1;post[w]=post[r]
        else:r+=1
        tot=sum(post[:r])
        profile[i,:]=0.
        for z in range(r):
            post[z]/=tot
            a=post[z]/(age[z]+96.*prior)
            for j in range(96):profile[i,j]+=a*freq[z,j]
    return profile

@lru_cache(1600)  # Six disjoint panels of 256 substreams; no recalculation across programs.
def forecast(sc,seed,hazard=.02,prior=.1):
    keys=stream(sc,int(seed))[0]
    return tracker(np.asarray(keys,dtype=np.int64),hazard,prior)

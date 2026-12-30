"""Independent alternative-threshold tally at a *fixed* sequence of actions."""
import numpy as np
from numba import njit
from .gpu import A,B,C,PA,PB
@njit(cache=True,nogil=True)
def interval_counts(tms,lengths,groups,route,limits):
    counts=np.zeros((len(limits),4),np.float64)
    n=len(tms);denom=np.zeros(4)
    for i in range(n):denom[groups[i]]+=127
    assert min(limits.ravel())>16*A+16*1152*B+C
    for device in range(4):
        line=np.where(route==device)[0]
        first=0;next_job=0;clock=0.;tick=0;kv=0;blocked=False
        stop=np.empty(len(line),np.int64)
        ng=np.zeros(4,np.int64)
        while first<len(line):
            m=next_job-first
            if m==0:clock=max(clock,tms[line[first]])
            if next_job<len(line) and tms[line[next_job]]<=clock and not blocked and m<16:
                idx=line[next_job];L=lengths[idx]
                dt=PA*L+PB;kv+=L+1
                stop[next_job]=tick+127
                next_job+=1
                gap=dt+(A*(m+1)+B*kv+C)
                for j in range(len(limits)):
                    for k in range(4):
                        if gap>limits[j,k]:counts[j,k]+=ng[k]
                ng[groups[idx]]+=1
                blocked=True
            else:
                assert m
                dt=A*m+B*kv+C
                kv+=m;tick+=1;blocked=False
                if stop[first]==tick:
                    idx=line[first]
                    kv-=lengths[idx]+128
                    ng[groups[idx]]-=1
                    first+=1
            clock+=dt
    return counts/np.maximum(denom,1.)

"""Exact event tape of the GPU service, for paired physical replay on ONE card.
Service completion times remain simulator-only. Waiting between GPU kernels is not replayed.
"""
import numpy as np
from collections import deque
from . import gpu
from ..sim import power,IDLE,decode,prefill,arrivals
from .lang import compile_pair

def tape(inputs,route,thresholds):
    """Regenerate the FIFO and the prefill/decode interlock independently from its dispatches."""
    t,sizes,groups=inputs
    n=len(route)
    by_card=[]
    tt=np.zeros(n)
    risk=np.zeros(4,dtype=int)
    hist=np.zeros(17,dtype=int)
    elapsed=[];active_seconds=0.;extra=0.
    for card in range(4):
        wait=deque(int(i) for i in np.flatnonzero(route==card))
        live=deque()
        tick=0;u=0.;kv=0;total=0
        fresh=False;ops=[]
        while wait or live:
            if not live and wait:u=max(u,t[wait[0]])
            if wait and t[wait[0]]<=u and not fresh and len(live)<16:
                j=wait.popleft();l=int(sizes[j])
                kv+=l+1;total+=l
                dt=prefill(l)
                tt[j]=u+dt-t[j]
                gap=dt+decode(len(live)+1,kv)
                for _,old in live:
                    g=groups[old]
                    if gap>thresholds[g]:risk[g]+=1
                live.append((tick+127,j))
                ops.append(j);fresh=True
            else:
                assert live
                dt=decode(len(live),kv)
                hist[len(live)]+=1;kv+=len(live);tick+=1
                ops.append(-1);fresh=False
            u+=dt;active_seconds+=dt*.001
            extra+=(power(len(live),total)-IDLE)*dt*.001
            while live and live[0][0]==tick:
                _,old=live.popleft()
                kv-=int(sizes[old])+128;total-=int(sizes[old])
        assert not live and kv==0 and total==0
        by_card.append(ops);elapsed.append(u*.001)
    assert hist@np.arange(17)==len(t)*127 and (tt>0).all()
    e=extra+4*IDLE*max(60.,max(elapsed))
    raw=np.r_[np.percentile(tt,95),risk/np.maximum(1,127*np.bincount(groups,minlength=4))]
    return dict(cards=by_card,raw=raw.tolist(),decodes=hist.tolist(),kernels=int(hist.sum())+n,
                active_s=active_seconds,active_J=extra+IDLE*active_seconds,
                service_E1000=e*1000/(128*n),duration_s=max(elapsed))
def prefix(sc,seed,seconds):
    xs=gpu.input_gpu(sc,seed)
    n=int(np.searchsorted(xs[0],seconds*1000,side='left'))
    assert n>0
    return tuple(v[:n].copy() for v in xs)
def execute(inputs,spec):
    program,m,key,opt=spec
    thr=np.asarray(gpu.ALT[key])
    ref=gpu.simulate6(*inputs,0,gpu.EMPTY,gpu.PARAM,np.empty((1,4),np.int64),thr,gpu.DUMMY)
    if m==4 and len(opt)>=31:
        out=gpu.simulate6(*inputs,m,compile_pair(program),np.asarray(opt),ref[3],thr,gpu.DUMMY,
                          gpu.reference_times(inputs,ref,key,len(opt)==32))
    else:
        out=ref if m==0 else gpu.simulate6(*inputs,m,compile_pair(program),
            np.array(opt) if opt else gpu.DEPLOY if m==2 else gpu.PARAM,ref[3],thr,gpu.DUMMY)
    e,r,a=out[:3]
    tr=tape(inputs,a,thr)
    np.testing.assert_allclose(np.r_[e,r],np.r_[tr['service_E1000'],tr['raw']],atol=1e-8,rtol=1e-11)
    tr['dispatch']=a.tolist()
    return tr

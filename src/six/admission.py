"""Optional protocol 14. Use only work present at the arrival, never later request data."""
import numpy as np
from numba import njit
from ..sim import D,P
A,B,C=D['a_ms_per_req'],D['b_ms_per_kv_tok'],D['c_ms']
PA,PB=P['a_ms_per_tok'],P['b_ms']

@njit(cache=True)
def forecast(j,i,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,t,thr):
    # Ring of at most 16 deadlines. FIFO permits at most one completion per
    # decode step; each prefill is followed by a decode. Include queued jobs.
    m=0;head=0;u=now[j];clock=tick[j];k=kv[j]
    expires=np.empty(16,np.int64);jobs=np.empty(16,np.int64)
    counts=np.zeros(4,np.int64);later=np.zeros(4,np.int64)
    for a in range(pos[j],start[j]):
        req=ids[j,a];assert req<i
        expires[m]=ends[req];jobs[m]=req
        m+=1;counts[groups[req]]+=1
    must=recent[j]>=0
    nxt=start[j]
    while True:
        while m and expires[head]==clock:
            req=jobs[head];counts[groups[req]]-=1
            k-=sizes[req]+128;head=(head+1)%16;m-=1
        if not must and m<16:
            last=nxt==end[j]
            req=i if last else ids[j,nxt]
            assert req<=i
            u=max(u,t) if last else u
            span=PA*sizes[req]+PB
            k+=sizes[req]+1
            gap=span+(A*(m+1)+B*k+C)
            if last:
                current=np.zeros(4,np.int64)
                for g in range(4):
                    if gap>thr[g]:current[g]=counts[g]
                return (u+span)-t,later,current
            for g in range(4):
                if gap>thr[g]:later[g]+=counts[g]
            counts[groups[req]]+=1
            jobs[(head+m)%16]=req;expires[(head+m)%16]=clock+127
            nxt+=1;u+=span;m+=1;must=True
        else:
            # Sum a run of decodes before the first possible admission.
            steps=1 if m<16 else expires[head]-clock
            assert steps>=1 and m>0
            u+=(A*m+B*k+C)*steps+B*m*(steps*(steps-1)*.5)
            clock+=steps;k+=steps*m;must=False

@njit(cache=True)
def protect(i,b,allowance,joint,reference,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,
            t,thr,committed,shadow,arrived,record):
    own,waiting,added=forecast(b,i,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,t,thr)
    record[0]=int(round(own*1.e6))
    record[1]=0;record[2]=0;record[3]=0;record[4]=0
    record[5:9]=added
    limit=reference+allowance+1.e-8
    if own<=limit:return b
    record[1]=1
    earliest=np.empty(4);charges=np.zeros((4,4),np.int64)
    charges[b]=added;earliest[b]=own
    ahead=committed+waiting
    for j in range(4):
        if j==b:continue
        delay,already,extra=forecast(j,i,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,t,thr)
        ahead+=already
        charges[j]=extra;earliest[j]=delay
    top=b
    for j in range(4):
        if j==b or earliest[j]>=own-1.e-8:continue
        safe=True
        if joint:
            for g in range(4):
                if (charges[j,g]>charges[b,g] and
                    ahead[g]+charges[j,g]>shadow[g]+.635*arrived[g]+1.e-9):safe=False
        if safe and ((earliest[j],end[j]-pos[j],j)<(earliest[top],end[top]-pos[top],top)):
            top=j
    record[0]=int(round(earliest[top]*1.e6))
    record[2]=int(earliest.min()>limit)
    record[3]=int(earliest.min()<=limit and earliest[top]>limit)
    record[4]=int(b!=top)
    record[5:9]=charges[top]
    return top
@njit(cache=True)
def certified(i,b,allowance,ref,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,t,thr,arrived,
              committed,record):
    # A deterministic current-prefix certificate, NOT a promise of future feasibility.
    n=len(sizes)
    bound=ref[i]+allowance+1.e-8
    k0=n+4*i
    limits=np.empty(4,np.int64)
    for g in range(4):
        limits[g]=int(ref[k0+g])+(127*arrived[g])//200
    chosen=b;winning=(1.e30,10**9,1.e30,10**9,10**9)
    feasible=False;fast=False;predicted=False;failure=False
    for j0 in range(5):
        j=j0-1
        if j==b:continue
        if j0==0:j=b
        delay,_,added=forecast(j,i,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,t,thr)
        extra=0
        for g in range(4):extra+=max(0,committed[g]+added[g]-limits[g])
        if j0==0:
            predicted=delay>bound
            failure=extra>0
        if delay<=bound:
            fast=True
            if not extra:feasible=True
        score=(max(delay-bound,0.),extra,delay,end[j]-pos[j],j)
        if score<winning:
            chosen=j
            winning=score
            record[0]=int(round(delay*1.e6))
            record[5:9]=added
        if j0==0 and feasible:break
    record[1]=int(predicted)
    record[2]=int(not fast)
    record[3]=0
    record[4]=int(b!=chosen)
    for g in range(4):committed[g]+=record[5+g]
    record[9]=int(not feasible)
    record[10]=int(winning[1])
    record[11]=int(failure)
    return chosen

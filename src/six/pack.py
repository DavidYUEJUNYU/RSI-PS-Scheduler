"""Third domain, append-only online bin packing. Synthetic training and public confirmation are separate."""
import csv,math,random
import numpy as np
from functools import lru_cache
from numba import njit
from .splits import ROOT
from .lang import score,LIM,compile_pair
SCENES=('uniform','center','two_modes','drifting','wide','rising')
# Simple handwritten rule, with a fallback to best fit. All its inputs are online features.
EXPERT=('value - loss + gain * 0.25','1')
DUMMY=np.zeros((1,10))
EMPTY=np.zeros((2,LIM),np.int32)
@lru_cache(4096)
def synthetic(scene,seed):
    # No parameters estimated from either external test file.
    rng=random.Random(56000000+500000*SCENES.index(scene)+int(seed))
    cap=120
    a=[]
    for t in range(320):
        if scene=='uniform':x=rng.randint(16,86)
        elif scene=='center':x=rng.gauss(47,17)
        elif scene=='two_modes':x=rng.gauss(rng.choice((33,68)),9)
        elif scene=='drifting':x=rng.gauss(53+17*math.sin(t*math.pi/160),13)
        elif scene=='wide':x=rng.randint(2,116)
        elif scene=='rising':x=rng.randint(12,50) if t<160 else rng.randint(54,97)
        else:raise KeyError(scene)
        a.append(max(1,min(cap,int(round(x)))))
    return np.asarray(a,dtype=np.int64),cap

@njit(cache=True,nogil=True)
def pack6(items,cap,mode,prog,tape):
    # mode 0 best fit, 2 generated pair, 3 first fit, 4 worst fit.
    # Represent all equivalent openings by the next unused bin; equal capacities
    # have identical features and can always be resolved by earliest bin id.
    n=len(items)
    bins=np.full(n,cap,np.int64)
    actions=np.empty(n,np.int64)
    b=0
    ref=np.zeros(cap+1,np.int64)
    prefix=np.zeros(cap+1,np.int64)
    receipt=np.zeros(cap+1,np.int64)
    candidate=np.empty(cap+1,np.int64)
    vals=np.empty(8);stack=np.empty(LIM)
    detail=np.zeros(12,np.int64)
    opened=0;size_total=0
    for i in range(n):
        x=items[i]
        assert 1<=x<=cap
        # Build one representative for each feasible residual in arrival order.
        count=0
        best=b
        for j in range(b):
            w=bins[j]
            if w<x or receipt[w]==i+1:continue
            receipt[w]=i+1
            candidate[count]=j;count+=1
            if best==b or w<bins[best]:best=j
        candidate[count]=b;count+=1
        chosen=best
        if mode==3:chosen=candidate[0]
        elif mode==4 and count>=2:
            chosen=candidate[0]
            for k in range(1,count-1):
                if bins[candidate[k]]>bins[chosen]:chosen=candidate[k]
        elif mode==2 and count>=2 and bins[best]!=x:
            # The current item is known. Demand estimates use only prior items.
            q=1
            while q<cap and prefix[q]<.05*i:q+=1
            if i==0:q=1
            top=-1.e12;best_value=-1.e12
            for k in range(count):
                j=candidate[k]
                c=cap if j==b else bins[j]
                left=c-x
                chance=prefix[left]/max(1,i)
                frag=min(1.,left/q)*np.exp(-36.*chance)
                vals[0]=(cap-c)/cap
                vals[1]=max(0.,1.-left/(.4*q+1.))
                vals[2]=1. if j==b else 0.
                vals[3]=min(1.,left/q)*max(0.,1.-left/(q+1.))
                vals[4]=left/cap
                vals[5]=min(1.,(b*cap-size_total)/(cap*8.))
                vals[6]=chance
                vals[7]=frag
                if len(tape)>1:
                    t=detail[10];detail[10]+=1
                    assert t<len(tape)
                    tape[t,:8]=vals;tape[t,8]=i;tape[t,9]=(1. if j==best else 0.)
                if j!=best and score(prog[1],vals,stack)<=0:continue
                z=score(prog[0],vals,stack)
                if j==best:best_value=z
                if z>top:top=z;chosen=j
            if top==best_value:chosen=best
        if chosen!=best:detail[0]+=1
        if chosen==b:
            b+=1
            if best!=chosen:detail[1]+=1
        assert bins[chosen]>=x
        bins[chosen]-=x;size_total+=x
        actions[i]=chosen
        if bins[chosen]==0:detail[2]+=1
        for k in range(x,cap+1):prefix[k]+=1
    assert bins.min()>=0 and (cap-bins).sum()==size_total
    detail[3]=(size_total+cap-1)//cap
    detail[4]=cap*b-size_total
    return float(b),np.array([float(detail[3])]),actions,np.empty((1,1),np.int64),detail
@lru_cache(4096)
def base6(sc,seed,key='main'):
    return pack6(*synthetic(sc,seed),0,EMPTY,DUMMY)
def policy_run(sc,seed,program=EXPERT,mode=2,opt=None,key='main',tape=DUMMY):
    assert mode in (0,2,3,4)
    if mode==0:return base6(sc,seed)
    return pack6(*synthetic(sc,seed),mode,compile_pair(program),tape)
def valid(items,cap,actions):
    slots={}
    for x,j in zip(items,actions):
        assert j>=0 and j<=len(slots)
        slots[j]=slots.get(j,0)+int(x)
        assert slots[j]<=cap
    assert len(actions)==len(items) and sum(slots.values())==sum(items)
    return len(slots)

def external():
    with (ROOT/'study6/packing_external/instances.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            yield row['suite'],row['instance'],int(row['capacity']),np.array(list(map(int,row['items'].split())),dtype=np.int64)

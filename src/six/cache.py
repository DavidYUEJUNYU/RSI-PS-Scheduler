"""Admission and eviction over a causal trace. The shadow LRU can never be evicted by code."""
import numpy as np
from numba import njit
from functools import lru_cache
from ..domains import stream
from .returnrate import forecast
from .lang import score,LIM,compile_pair
SCENES=('hot','scan','switch','mixed','drift','longscan')
HAND=('gain + value - risk','gain + value - risk')
# bypass, frequency mix, staleness, relative price exponent, missing limit in integer percent
PARAM=np.array([1.,.6,32.,1.,1.,0.,0.,0.,.04,.5,0.,0.])
# mode 8 uses the bounded Bayesian change-point filter and a square-root price feature.
DEPLOY=np.array([1.,.6,32.,.5,1.,0.,0.,8.,.01,.3,1.,24.])
EXPERT=('-loss - risk * 0.25','1')
@lru_cache(8192)
def input_cache(sc,seed):
    return tuple(np.asarray(z,dtype=np.int64) for z in stream(sc,int(seed)))

@njit(cache=True,nogil=True)
def simulate_cache(trace,prices,mode,prog,opt,predict,tape):
    # resident order is the insertion order. It matches the v5 Python dict tie breaker.
    n=len(trace);slots=0
    shadow=np.zeros(96,np.uint8)
    order=np.empty(12,np.int64)
    resident=np.zeros(96,np.uint8)
    live=np.empty(12,np.int64)
    last=np.full(96,-999,np.int64)
    recent=np.zeros(96,np.int64)
    small=np.zeros(96,np.int64)
    uses=np.zeros(96,np.int64)
    decay=np.zeros(96)
    factor=np.exp(-opt[8]*np.arange(1400))
    novelty=np.zeros(96)
    # Five causal estimates. Each is scored against the NEXT observation and
    # only updates its evidence for later requests. No held-out future counts.
    hist=np.zeros((5,96))
    total=np.zeros(5);quality=np.zeros(5);coef=np.zeros(5)
    factor5=np.exp(-np.array([1/6.,1/12.,1/24.,1/64.,1/160.]))
    multiplier=np.ones(5)
    out=np.empty(n,np.int64)
    charge=0;miss=0;debt=0;off=0
    vals=np.empty(8);stack=np.empty(LIM)
    detail=np.zeros(12,np.int64)
    for i in range(n):
        k=trace[i]
        if mode==2 and 4.<=opt[7]<6.:
            mx=-1.e10
            for l in range(5):
                multiplier[l]*=factor5[l]
                total[l]*=factor5[l]
                total[l]+=1.
                hist[l,k]+=1./multiplier[l]
                p=(hist[l,k]*multiplier[l]-1.+opt[9])/(total[l]-1.+96.*opt[9])
                quality[l]=quality[l]*opt[8]+np.log(p)
                mx=max(mx,quality[l])
            weight_total=0.
            for l in range(5):
                coef[l]=np.exp((quality[l]-mx)*opt[11]);weight_total+=coef[l]
            for l in range(5):
                coef[l]*=multiplier[l]/((total[l]+96.*opt[9])*weight_total)
        old=shadow[k]
        q=0
        if old:
            while order[q]!=k:q+=1
        elif slots==12:shadow[order[0]]=0
        else:q=slots;slots+=1
        for h in range(q,slots-1):order[h]=order[h+1]
        shadow[k]=1;order[slots-1]=k
        debt+=int(old)-int(resident[k])
        if resident[k]:out[i]=96
        else:
            miss+=1;charge+=prices[k]
            if not old and slots<=12 and q+1==slots:
                # Before the first full state there is no bypass. Later all new keys shift from q=0.
                live[slots-1]=k;resident[k]=1
                out[i]=97
            else:
                assert slots==12
                missing=0
                for h in range(12):missing+=1-resident[order[h]]
                slack=int((i+1)*opt[4]//100)-debt-missing
                tight=slack<0
                if tight:detail[1]+=1
                assert slack>=-1
                choice=-1
                for h in range(12):
                    j=live[h]
                    if tight and shadow[j]:continue
                    if choice<0 or last[j]<last[live[choice]]:choice=h
                assert choice>=0
                ref=choice;m=prices[live[ref]]
                top=-1.e8
                if mode>0:
                    for h in range(13 if mode==2 and not tight and opt[0] else 12):
                        j=live[h] if h<12 else k
                        if tight and shadow[j]:continue
                        gap=i-last[j]
                        vals[0]=(m-prices[j])/12.
                        vals[1]=min(1.,gap/32.)
                        vals[2]=prices[j]/12.
                        vals[3]=min(1.,recent[j]*.25)
                        if mode==2:
                            freq=recent[j]*opt[1]+small[j]*(1-opt[1])
                            f=min(1.,freq/4.)
                            # Through i-1. k is an optional new victim. A return after a long gap is evidence.
                            if j==k:
                                f=min(1.,f+(.15 if uses[j] else 0.))
                            v=min(1.,gap/opt[2])
                            price=prices[j]/12.
                            if opt[3]==.5:price=np.sqrt(price)
                            elif opt[3]==0.:price=1.
                            weight=(.125+f)*price
                            vals[0]=(m-prices[j])/12.
                            vals[1]=v
                            vals[2]=price
                            vals[3]=f
                            vals[4]=min(1.,max(0.,(slack+1)/4.))
                            vals[5]=1.*shadow[j]
                            vals[6]=min(1.,decay[j]/4.)
                            vals[7]=weight
                            if opt[7]>0.:
                                # Predicted re-use from completed recurrence gaps. Recent unique
                                # objects reduce the lifetime of earlier population estimates.
                                g=gap if opt[11]==0 else gap+(novelty[j]-off) * opt[11]
                                idx=max(0,min(1399,int(g)))
                                w=(decay[j]+opt[9])*factor[idx]
                                if j==k:w+=opt[10]
                                prob=w/(1+w)
                                vals[3]=prob
                                vals[6]=min(1.,freq/4.)
                                vals[7]=price*prob
                                if opt[7]>=2.:
                                    vals[2]=price*prob
                                    vals[0]=m/12.-vals[2]
                                if opt[7]>=3.:
                                    vals[0]=m/12.-price*(.25+.75*prob)
                                    vals[1]=1.-prob
                                    vals[2]=price
                            if opt[5]==1.:
                                vals[0]=max(-1.,min(1.,(m-prices[j])/12.+.45*v-.45*f))
                            if opt[6]==1.:
                                vals[1]=max(0.,1.-1./(1.+gap/8.))
                            if 4.<=opt[7]<6.:
                                pred=0.
                                for l in range(5):
                                    pred+=coef[l]*hist[l,j]
                                if j==k:pred*=opt[10]
                                prob=1.-1./(1.+pred*24)
                                vals[3]=prob
                                vals[6]=min(1.,freq/4.)
                                vals[7]=price*prob
                                vals[0]=(m-prices[j])/12.
                                vals[1]=v
                                if opt[7]>=5.:
                                    vals[0]=.5-price*prob
                                    vals[2]=price*prob
                                    vals[1]=1.-prob
                            if opt[7]>=6.:
                                pred=predict[i,j]
                                if j==k:pred*=opt[10]
                                prob=1.-1./(1.+pred*opt[11])
                                vals[3]=prob
                                vals[6]=min(1.,freq/4.)
                                vals[7]=price*prob
                                vals[0]=(m-prices[j])/12.
                                vals[1]=v
                                if opt[7]>=7.:
                                    vals[0]=.5-price*prob
                                    vals[2]=price*prob
                                    vals[1]=1.-prob
                            if opt[7]==8.:
                                # Compare the foregone reuse of the fallback to that of this victim.
                                v0=predict[i,live[ref]]*opt[11]
                                vals[0]=(m-prices[j])/12.
                                vals[1]=np.sqrt(m/12.)*v0/(1.+v0)
                                vals[2]=price
                        if len(tape)>1:
                            r=detail[10];detail[10]+=1
                            assert r<len(tape)
                            tape[r,:8]=vals;tape[r,8]=i;tape[r,9]=1. if h==ref else 0.
                        if h!=ref and score(prog[1],vals,stack)<=0:continue
                        z=score(prog[0],vals,stack)
                        if z>top:top=z;choice=h
                if choice!=ref:detail[0]+=1
                if choice==12:
                    out[i]=k;detail[2]+=1
                else:
                    victim=live[choice]
                    out[i]=victim
                    resident[victim]=0
                    for h in range(choice,11):live[h]=live[h+1]
                    live[11]=k
                    resident[k]=1
                    missing=missing-1+int(shadow[victim])
                # The only increase comes from evicting a current shadow member.
                assert (debt+missing)*100<=(i+1)*opt[4]
                detail[3]=max(detail[3],debt)
                detail[4]+=missing
        if i>=64:recent[trace[i-64]]-=1
        if i>=16:small[trace[i-16]]-=1
        recent[k]+=1;small[k]+=1;uses[k]+=1
        if i-last[k]>48:off-=1
        novelty[k]=off
        if opt[7]>0:decay[k]=decay[k]*factor[min(1399,i-last[k])]+1.
        else:decay[k]=decay[k]*np.exp(-.018*(i-last[k]))+1.
        last[k]=i
    return charge/n,np.array([miss/n]),out,np.empty((1,1),np.int64),detail

DUMMY=np.zeros((1,1))
EMPTY=np.zeros((2,LIM),np.int32)
@lru_cache(8192)
def base6(sc,seed,key='main'):
    return simulate_cache(*input_cache(sc,seed),0,EMPTY,PARAM,DUMMY,DUMMY)
def policy_run(sc,seed,program=HAND,mode=2,opt=None,key='main',tape=DUMMY):
    if mode==0:return base6(sc,seed,key)
    opt=(DEPLOY if mode==2 else PARAM) if opt is None else opt
    pred=forecast(sc,seed,opt[8],opt[9]) if mode==2 and opt[7]>=6 else DUMMY
    return simulate_cache(*input_cache(sc,seed),mode,compile_pair(program),opt,pred,tape)

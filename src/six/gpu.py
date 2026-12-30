"""Local four-replica simulator, preserving the v1-v5 arrival, energy and delay definition.
All dynamic inputs are measurable from the prefix. A shadow least-load run supplies
past stall charges. Protocol 14 also checks the current prefix TTFT. No forecast has access to a future arrival or to its group.
"""
import numpy as np
from numba import njit
from functools import lru_cache
from ..sim import ALT,THR,IDLE,D,P,arrivals,power
from .admission import protect,certified
from .lang import score,LIM,compile_pair
SCENES=('low','mid','high','burst','shift','flash')
LIMITS=np.array(THR)
A,B,C=D['a_ms_per_req'],D['b_ms_per_kv_tok'],D['c_ms']
PA,PB=P['a_ms_per_tok'],P['b_ms']
W=np.zeros((17,65))
for _b in range(1,17):
    for _l in range(_b,4*_b+1):W[_b,_l]=power(_b,_l*256)-IDLE
# window, low, warm-up seconds, wait cap, load gap, relief, medium, debounce,
# medium ceiling, max short count, credit, modetie, medium credit, packing cap, phase, shadow, saturation, tau boost, smooth
PARAM=np.array([32.,2.62,1.2,45.,10.,1.,5.9,7.,14.,30.,1.,0.,.7,13.,0.,1.,0.,0.,0.,0.])
V5=np.array([32.,2.62,1.2,45.,10.,1.,100.,7.,14.,30.,1.,0.,.7,13.,0.,1.,0.,0.,0.,0.])
# Causal dispatch limits chosen only in development. Negative last limits denote ceilings.
DEPLOY=np.array([32.,2.62,1.2,105.,10.,1.,5.7,4.5,14.,30.,.90,12.,.70,12.,5.2,1.,-144.,-45.,2.5,105.])
HAND=('gain + value - risk','gain + value - risk')
EXPERT=('gain * room - past','gain * room - past')
@lru_cache(4096)
def input_gpu(sc,seed):
    x=arrivals(sc,int(seed))
    return (np.array([a[0] for a in x]),np.array([a[1] for a in x],dtype=np.int64),
            np.array([a[2] for a in x],dtype=np.int64))

@njit(cache=True)
def choose(now,counts,load,recent,active,kv,life,L,g,t,thr,prog,opt,base,billed,credits,
           v5,medium,stack,vals,details,tape,request):
    m=load[base]
    if m>2 and (v5 or not medium):return base
    gap=PA*L+PB+(A*(m+1)+B*(kv[base]+L+1)+C)
    best=0.
    pick=base
    urgent=(not v5 and opt[11]>0. and medium and (recent[base]>=0 or load[base]>active[base]))
    relief=1.e9
    for j in range(4):
        if j==base or load[j]==0 or active[j]!=load[j]:continue
        next_tick=0.
        if recent[j]>=0:
            if v5 or opt[19]<=0:continue
            next_tick=A*load[j]+B*kv[j]+C
            if now[j]-t+next_tick>opt[19]:continue
        if load[j]-m>opt[4] or (not v5 and load[j]>=opt[13]):continue
        dt=max(0.,now[j]+next_tick-max(t,now[base]))
        if dt>opt[3]:continue
        if not v5 and opt[16]<0 and dt+PA*L+PB>-opt[16]:continue
        if not v5 and opt[17]<0 and (m+load[j]>=13 or load[j]>=10) and dt>-opt[17]:continue
        jp=PA*L+PB+(A*(load[j]+1)+B*(kv[j]+L+1)+C)
        tot=0.;own=0.;ok=True;room=1.;diff=0.
        for k in range(4):
            l=counts[j,k] if jp>thr[k] else 0
            f=counts[base,k] if gap>thr[k] else 0
            diff+=l-f
            inc=max(0,l-f)
            billed[j,k]=inc
            if inc>credits[k]+1e-9:ok=False
            if inc>0:room=min(room,credits[k]/(2+inc))
            tot+=inc;own+=l
        if not ok:continue
        h=life[j]
        vals[0]=h
        vals[1]=load[j]/8.
        vals[2]=1.-h+dt/45.
        vals[3]=min(1.,tot/2.)
        vals[4]=room
        vals[5]=m/8.
        vals[6]=life[base]
        vals[7]=own/8.
        if not v5:
            # Signed opportunity against opening or keeping a lighter replica.
            vals[0]=min(1.,.58*h+.42*(1-life[base])+.06*max(-4.,min(4.,-diff)))
            vals[1]=min(1.,(load[j]-m+1)/6.)
            vals[2]=min(1.,(.48*(1-h)+.52*dt/45.))
            vals[3]=min(1.,tot*.32+own*.04+.085*(g==0))
            vals[5]=min(1.,(m+load[j])/18.)
            vals[7]=min(1.,(load[j]/16.)**2+max(0.,diff)/8.)
        if urgent:
            z=now[j]+next_tick-t+opt[11]*(load[j]-m)
            if not next_tick and load[j]-m<=4 and z<relief:
                relief=z;pick=j
            continue
        if len(tape)>1:
            p=details[10];details[10]+=1
            assert p<len(tape)
            tape[p,:8]=vals;tape[p,8]=request;tape[p,9]=0.
        if score(prog[1],vals,stack)<=0:continue
        s=score(prog[0],vals,stack)
        if s>best:
            best=s
            pick=j
    return pick

@njit(cache=True)
def wait_est(j,now,tick,kv,start,pos,end,ids,ends,sizes,recent,t):
    # Causal release time for a tail admission. A pending decode must finish first.
    r=pos[j];s=start[j];u=now[j];m=s-r
    a=tick[j];k=kv[j]
    must=recent[j]>=0
    while True:
        while r<start[j] and ends[ids[j,r]]==a:
            k-=sizes[ids[j,r]]+128
            m-=1;r+=1
        if m<16 and not must:
            if s==end[j]:return max(0.,u-t)
            L=sizes[ids[j,s]];s+=1
            u+=PA*L+PB
            k+=L+1;m+=1
            must=True
        else:
            if m==16 and r>=start[j]:return 1.e6+max(0.,u-t)
            steps=1 if m<16 else ends[ids[j,r]]-a
            u+=(A*m+B*k+C)*steps+B*m*(steps*(steps-1)*.5)
            a+=steps
            k+=m*steps
            must=False

@njit(cache=True)
def delayed(chosen,default,cut,limit,min_jobs,now,recent,loads,pending,kv,counts,
            stall,shadow,cnt,t,sizes_i,thr):
    # Protocol 11 only. No request later than the current admission is visible.
    # If queues are nonempty we do not speculate about their behavior.
    if pending[chosen]!=loads[chosen] or loads[default]<min_jobs:return chosen
    cost=PA*sizes_i+PB
    own=max(0.,now[chosen]-t)
    if recent[chosen]>=0:own+=A*loads[chosen]+B*kv[chosen]+C
    cap=min(cut,limit-cost)
    if own<=cap:return chosen
    ix=chosen;best=1.e12
    for j in range(4):
        if pending[j]!=loads[j] or loads[j]>=16:continue
        wait=max(0.,now[j]-t)
        if recent[j]>=0:wait+=A*loads[j]+B*kv[j]+C
        if wait>cap or wait>=own:continue
        # Include the keys generated by the one decode that is committed.
        ahead=kv[j]+(loads[j] if recent[j]>=0 else 0)
        tick=cost+A*(loads[j]+1)+B*(ahead+sizes_i+1)+C
        fits=True
        for k in range(4):
            x=counts[j,k] if tick>thr[k] else 0
            if x and x+stall[k]>shadow[k]+.635*cnt[k]+1.e-9:
                fits=False;break
        if fits:
            metric=wait+10.*(loads[j]-loads[default])
            if metric<best:ix=j;best=metric
    return ix

@njit(cache=True,nogil=True)
def simulate6(tms,sizes,groups,mode,prog,opt,ref,thr,tape,deadline=None):
    # mode 0 least load, 1 fifth edition, 2 sixth, 3 round robin,
    # 4 exploratory latency controller (only with explicitly extended options).
    if mode==4:assert len(opt)>=24
    n=len(sizes)
    now=np.zeros(4)
    tick=np.zeros(4,np.int64)
    length=np.zeros(4,np.int64)
    kv=np.zeros(4,np.int64)
    counts=np.zeros((4,4),np.int64)
    loads=np.zeros(4,np.int64)
    # Device pending and running jobs are two slices of one per-card FIFO.
    ids=np.empty((4,n),np.int64)
    ends=np.empty(n,np.int64)
    pos=np.zeros(4,np.int64)
    start=np.zeros(4,np.int64)
    end=np.zeros(4,np.int64)
    recent=np.full(4,-1,np.int64)
    stall=np.zeros(4,np.int64)
    cnt=np.zeros(4,np.int64)
    pending=np.zeros(4,np.int64)
    joules=np.zeros(4)
    tt=np.zeros(n)
    dest=np.empty(n,np.int64)
    # Reference counts before the admission of i. Populated by the least-load pass.
    # In other modes the prefix output is a defined, unused zero placeholder.
    if deadline is not None:
        assert mode==4
        if len(opt)==32:
            assert len(deadline)==5*n
            prefix=np.zeros((n,12),np.int64)
        else:
            assert len(opt)==31 and len(deadline)==n
            prefix=np.zeros((n,9),np.int64)
    else:
        prefix=np.zeros((n if mode==0 else 1,4),np.int64)
    committed=np.zeros(4,np.int64)
    budget=np.zeros(4)
    bill=np.zeros((4,4))
    life=np.zeros(4)
    vals=np.empty(8)
    stack=np.empty(LIM)
    details=np.zeros(12,np.int64)
    a=0;z=0;y=0
    last_full=-1.e9
    long_admissions=0
    for i in range(n+1):
        t=tms[i] if i<n else 1.e30
        for j in range(4):
            u=now[j]
            while u<=t and loads[j]:
                # At most one completion at a tick, because we prefill one at a time.
                if pos[j]<start[j]:
                    old=ids[j,pos[j]]
                    if ends[old]==tick[j]:
                        counts[j,groups[old]]-=1
                        length[j]-=sizes[old]
                        kv[j]-=sizes[old]+128
                        loads[j]-=1
                        pos[j]+=1
                        if loads[j]==0:break
                act=start[j]-pos[j]
                if start[j]<end[j] and recent[j]<0 and act<16:
                    r=ids[j,start[j]]
                    start[j]+=1
                    L=sizes[r];g=groups[r]
                    u=max(tms[r],u)
                    dt=PA*L+PB
                    length[j]+=L
                    kv[j]+=L+1
                    ends[r]=tick[j]+127
                    # Its next operation is a decode, even when more jobs are waiting.
                    # Therefore the charge for pre-existing sessions is known now.
                    gap=dt+(A*(act+1)+B*kv[j]+C)
                    for k in range(4):
                        if gap>thr[k]:stall[k]+=counts[j,k]
                    counts[j,g]+=1
                    recent[j]=r
                    tt[r]=u+dt-tms[r]
                    act+=1
                else:
                    dt=A*act+B*kv[j]+C
                    tick[j]+=1
                    kv[j]+=act
                    recent[j]=-1
                joules[j]+=W[act,length[j]//256]*dt/1000
                u+=dt
            now[j]=u
        if i==n:break
        k=groups[i];L=sizes[i]
        cnt[k]+=1
        b=0;full=False
        for j in range(4):
            if loads[j]<loads[b]:b=j
            if loads[j]>=16:full=True
            pending[j]=start[j]-pos[j]
            life[j]=(ends[ids[j,start[j]-1]]-tick[j])/127. if pending[j]>0 else 0.
        if mode==0:
            for f in range(4):prefix[i,f]=stall[f]
        elif mode==3:b=i%4
        else:
            v5=mode==1
            if full:last_full=t
            while tms[a]<=t-opt[0]*1000:a+=1
            while tms[z]<=t-2000:z+=1
            while tms[y]<=t-6000:y+=1
            recent_n=i-z+1
            rate=(i-a+1)/min(opt[0],max(1.,t*.001))
            drained=opt[5]>0. and t-last_full<=20000 and recent_n<=12
            med=(not v5 and t>=1000*opt[7] and opt[6]<=rate<=opt[8] and recent_n<=opt[9]
                   and t-last_full>20000 and loads[b]<13)
            low=rate<=opt[1]
            if not v5 and opt[18]>0.:
                # Suppress consolidation when the short rate abruptly outruns its history.
                med=med and (i+1-y)<=6*(rate+opt[18])
                if opt[18]<2.:
                    med=med and recent_n<=2*rate+8 and loads[b]<7
            if not v5 and opt[14]>0:
                secs=min(opt[0],t*.001)
                cutoff=opt[20] if mode==4 else opt[14]*.65
                low=low and 2*secs-.693147*(i-a+1)>=cutoff
                med=med and .693147*(i-a+1)-4*secs>=opt[14]
            if v5:budget[k]+=.635*opt[10]
            if not v5 and 0<opt[16]<=16 and (full or loads[b]>=opt[16]):
                # If all workers are busy, prefer the worker with the earliest entry slot.
                first=1.e20;j0=b
                for h in range(4):
                    wait=wait_est(h,now,tick,kv,start,pos,end,ids,ends,sizes,recent,t)
                    w=wait+opt[17]*loads[h]
                    if w<first:first=w;j0=h
                if j0!=b:
                    details[4]+=1
                    details[0]+=1
                b=j0
                low=False;med=False;drained=False
            steady=med
            if mode==4 and len(opt)>=29 and opt[28]>0:
                steady=steady or (rate>=opt[28] and rate<=14.5 and t>opt[7]*1000 and (i+1-y)<=6*(rate+4.))
            if mode==4 and len(opt)>=28 and opt[26]>0 and loads[b]>=opt[26] and steady and not full:
                # Rebalance only under persistent traffic, outside of a detected spike.
                # The reference and candidate wait estimates are prefix-only.
                first=1.e20;j0=b
                for h in range(4):
                    wait=wait_est(h,now,tick,kv,start,pos,end,ids,ends,sizes,recent,t)
                    merit=wait+opt[27]*(loads[h]-loads[b])
                    if merit<first:
                        fits=True
                        ahead=kv[h]+(loads[h] if recent[h]>=0 else 0)
                        delta=PA*L+PB+A*(loads[h]+1)+B*(ahead+L+1)+C
                        for g0 in range(4):
                            if delta>thr[g0] and counts[h,g0]+stall[g0]>ref[i,g0]+.635*cnt[g0]+1.e-9:
                                fits=False;break
                        if fits:first=merit;j0=h
                if j0!=b:
                    details[4]+=1;details[0]+=1
                    b=j0
                low=False;med=False;drained=False
            if t>=opt[2]*1000 and (low or drained or med) and not full:
                if not v5:
                    for f in range(4):
                        frac=opt[12] if med else opt[10]
                        budget[f]=max(0.,cnt[f]*.635*frac+(ref[i,f]-stall[f])*opt[15])
                j=choose(now,counts,loads,recent,pending,kv,life,L,k,t,thr,prog,opt,b,bill,budget,
                        v5,med,stack,vals,details,tape,i)
                if mode==4 and opt[21]>0. and med:
                    redirect=delayed(j,b,opt[21],opt[22],opt[23],now,recent,loads,pending,kv,counts,
                                     stall,ref[i],cnt,t,L,thr)
                    if redirect!=j:details[7]+=1
                    j=redirect
                if j!=b:
                    for f in range(4):budget[f]-=bill[j,f]
                    details[0]+=1
                    details[1+int(med)]+=1
                    if drained:details[3]+=1
                    if med and (recent[b]>=0 or loads[b]>pending[b]) and opt[11]>0:details[5]+=1
                    if recent[j]>=0:details[6]+=1
                b=j
            if mode==4 and len(opt)>=26 and opt[24]>0.:
                # A launch planned at the queue tail cannot be delayed by arrivals
                # that come after it. Charge it when it is routed, not upon completion.
                est=wait_est(b,now,tick,kv,start,pos,end,ids,ends,sizes,recent,t)+PA*L+PB
                if est>opt[24]:
                    if long_admissions+1>opt[25]*(i+1) and not full and med:
                        h=delayed(b,b,1.e6,opt[24],0.,now,recent,loads,pending,kv,counts,
                            stall,ref[i],cnt,t,L,thr)
                        if h!=b:
                            details[7]+=1
                            b=h
                            est=wait_est(b,now,tick,kv,start,pos,end,ids,ends,sizes,recent,t)+PA*L+PB
                    if est>opt[24]:long_admissions+=1
        if deadline is not None:
            if len(opt)==32:
                b=certified(i,b,opt[29],deadline,now,tick,kv,start,pos,end,ids,ends,sizes,groups,recent,t,thr,
                            cnt,committed,prefix[i])
            else:
                b=protect(i,b,opt[29],opt[30]>0.,deadline[i],now,tick,kv,start,pos,end,ids,ends,sizes,
                          groups,recent,t,thr,stall,ref[i],cnt,prefix[i])
        dest[i]=b
        ids[b,end[b]]=i
        end[b]+=1
        loads[b]+=1
    assert loads.sum()==0
    wall=max(60000.,np.max(now))
    E=(4*IDLE*wall/1000+sum(joules))*1000/(128*n)
    q=np.sort(tt);p=.95*(n-1);i=int(p)
    raw=np.empty(5)
    raw[0]=q[i]+(q[min(n-1,i+1)]-q[i])*(p-i)
    for f in range(4):raw[f+1]=stall[f]/max(1,cnt[f]*127)
    return E,raw,dest,prefix,details

DUMMY=np.zeros((1,10))
EMPTY=np.zeros((2,LIM),np.int32)
@lru_cache(4096)
def base6(sc,seed,key='main'):
    return simulate6(*input_gpu(sc,seed),0,EMPTY,PARAM,np.empty((1,4),dtype=np.int64),np.array(ALT[key]),DUMMY)
def reference_times(inputs,base,key,ledger=False):
    from .accounting import replay
    if ledger:
        charges=np.zeros((len(inputs[0]),4),np.int64)
        service=replay(*inputs,base[2],np.asarray(ALT[key]),charges)
        return np.r_[service[0],charges.cumsum(0).ravel().astype(float)]
    return replay(*inputs,base[2],np.asarray(ALT[key]))[0]
@lru_cache(4096)
def prefix_times(sc,seed,key,ledger=False):
    return reference_times(input_gpu(sc,seed),base6(sc,seed,key),key,ledger)
def policy_run(sc,seed,program=HAND,mode=2,opt=None,key='main',tape=DUMMY):
    data=input_gpu(sc,seed);b=base6(sc,seed,key)
    if mode==0:return b
    if mode==4 and (opt is None or len(opt)<24):raise ValueError('Missing protocol 11 parameters')
    if mode==4 and len(opt)>=31:
        return simulate6(*data,mode,compile_pair(program),opt,b[3],np.array(ALT[key]),tape,prefix_times(sc,seed,key,len(opt)==32))
    return simulate6(*data,mode,compile_pair(program),(DEPLOY if mode==2 else PARAM) if opt is None else opt,b[3],np.array(ALT[key]),tape)

"""Prefix-only action shielding. Both domains have an action ranking and an admission test.
All generated code is interpreted, never executed by Python.
"""
from collections import OrderedDict, deque
from functools import lru_cache
from .sim import BASE, simulate, prefill, decode
from .domains import baseline,stream,signature
from .programs import compile_line

FIELDS=('gain','value','cost','risk')
def compiled(p):
    return [compile_line(c,'basis',FIELDS) for c in p]

def router(policy,window=32,rate=2.62,warmup=1200,credit=1.,wait=45,cap=10,relief=True):
    priority,admit=compiled(policy)
    tokens=[0.]*4
    past=deque();short=deque();last_full=-1.e9
    def place(cards,t,L,g,i,thr):
        nonlocal last_full
        loads=[x.load for x in cards]
        m=min(loads)
        b=loads.index(m)
        tokens[g]+=127*.005*credit
        past.append(t)
        while past[0]<=t-window*1000:past.popleft()
        intensity=len(past)/min(window,max(1,t*.001))
        if max(loads)>=16:last_full=t
        short.append(t)
        while short[0]<=t-2000:short.popleft()
        drained=relief and t-last_full<=20000 and len(short)<=12
        if t<warmup or (intensity>rate and not drained) or m>2 or max(loads)>=16:return b
        def penalties(j):
            c=cards[j]
            gap=prefill(L)+decode(c.load+1,c.kv+L+1)
            return [k if gap>q else 0 for k,q in zip(c.counts,thr)]
        ref=penalties(b)
        best=0.;pick=b
        for j,c in enumerate(cards):
            if j==b or not c.load or c.queue or c.load-m>cap or c.recent is not None:continue
            delta=max(0.,c.now-max(t,cards[b].now))
            if delta>wait:continue
            extra=[max(0,x-y) for x,y in zip(penalties(j),ref)]
            if any(z>u+1.e-9 for z,u in zip(extra,tokens)):continue
            life=(c.running[-1][0]-c.tick)/127 if c.running else 0.
            vals=(life,c.load/8,1-life+delta/45,min(1,sum(extra)/2))
            if admit(vals)<=0:continue
            s=priority(vals)
            if s>best:best=s;pick=j;bill=extra
        if pick!=b:
            for z,u in enumerate(bill):tokens[z]-=u
        return pick
    return place

def gpu(policy,scene,seed,**opts):
    a=[]
    y=simulate(BASE,scene,seed,router=router(policy,**opts),audit=a)
    assert len(a)==y['completed']==y['n']
    return y['e'],(y['tt'],*y['risk']),y['n'],signature(v[4] for v in a)

def cache(policy,scene,seed,limit=.01,history=64,check=False,backup=False,include=True):
    trace,prices=stream(scene,seed)
    rank,allow=compiled(policy)
    shadow=OrderedDict()
    resident={}
    recent=[0]*96
    last=[-999]*96
    debt=miss=charge=0
    trail=[]
    for i,k in enumerate(trace):
        old=k in shadow
        if old:shadow.move_to_end(k)
        else:
            if len(shadow)>=12:shadow.popitem(last=False)
            shadow[k]=1
        debt+=int(old)-int(k in resident)
        if k in resident:
            trail.append(96)
        else:
            miss+=1;charge+=prices[k]
            if len(resident)<12:
                trail.append(97);resident[k]=i
            else:
                base=min(resident,key=last.__getitem__)
                # After introducing k, evicting an object in the shadow costs one unit of slack.
                absent=sum(j not in resident for j in shadow)
                tight=debt+absent>limit*(i+1)+1e-10 and not backup
                safe=[j for j in resident if j not in shadow] if tight else list(resident)
                chosen=min(safe,key=last.__getitem__) if tight else base
                if not (backup and debt>limit*(i+1)):
                    refchoice=chosen; m=prices[refchoice]
                    best=-float('inf')
                    for j in safe:
                        if not include and j==refchoice:continue
                        elapsed=min(1,(i-last[j])/32)
                        vals=((m-prices[j])/12, elapsed,prices[j]/12,min(1,recent[j]/4))
                        if j!=refchoice and allow(vals)<=0:continue
                        s=rank(vals)
                        if s>best:best=s;chosen=j
                del resident[chosen];resident[k]=i
                trail.append(chosen)
        if check:
            assert len(resident)==len(shadow)<=12
            if not backup:assert debt+len(shadow.keys()-resident.keys())<=limit*(i+1)+1e-10
        if i>=history:recent[trace[i-history]]-=1
        recent[k]+=1;last[k]=i
    return charge/len(trace),(miss/len(trace),),len(trace),signature(trail)

def calc(task,policy,sc,s,**opts):
    ref=baseline(task,sc,s)
    now=ref if policy=='base' else (gpu if task=='gpu' else cache)(policy,sc,s,**opts)
    assert ref[2]==now[2]
    tol=(50.,.005,.005,.005,.005) if task=='gpu' else (.01,)
    return dict(scene=sc,seed=s,n=now[2],cost=now[0],raw=now[1],
                limits=[(a-b)/t for a,b,t in zip(now[1],ref[1],tol)],behavior=now[3])

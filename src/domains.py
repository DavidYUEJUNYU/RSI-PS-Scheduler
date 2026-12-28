"""Independent online decisions behind a shared two-program evaluation interface.

Adapters expose a minimised cost, a vector of increases measured in units of
the constraints, and a fingerprint of the decisions on one episode.
"""
from collections import deque
from functools import lru_cache
import hashlib
import random
from .sim import BASE, SCENES, prefill, decode, simulate
from .programs import compile_line
from .grammar import NAMES

CACHE_NAMES=dict(basis=('age','uses','cost','recent','price','demand','fill','burst'),
                 guard=('gap','seen','value','hits','fast','slow','load'))
NAMES_BY_TASK={'gpu':NAMES,'cache':CACHE_NAMES}
START={'gpu':('life','fast + spread'),'cache':('age','0 * seen')}
MANUAL={'gpu':('fill + life / 8 - late / 8','0 * pressure'),
        'cache':('age / (cost + 0.1)','0 * seen')}
SCENARIOS={'gpu':tuple(SCENES[:4]),'cache':('hot','scan','switch','mixed')}
STRESS={'gpu':('shift','flash'),'cache':('drift','longscan')}
TASK={
'gpu':"""Minimize joules per 1000 generated tokens on four GPUs. The least loaded GPU is the default. The largest basis wins among eligible busy GPUs unless alarm >= 0.5 vetoes that candidate. Use busy GPUs to batch requests together, limit extra P95 wait to 50 ms and each user group's extra stall rate to 0.5 percentage points.""",
'cache':"""Manage 12 cache slots. On each miss, if the cache is full, bypass the incoming item when alarm >= 0.5, else evict the resident with the highest basis. Minimize total retrieval cost per request, keeping miss rate within one percentage point above LRU. Protect frequently reused and expensive items."""}
ROLES={
'gpu':dict(
basis="priority for a busy GPU. idle: default idle indicator, fill: jobs/8, floor: minimum jobs/3, life: remaining work, size: prompt length/1024, late: extra exposed users, wait: extra wait/25ms, pressure: total jobs/16",
guard="veto for a candidate. pressure: total jobs/16, peak: candidate jobs/8, floor: minimum jobs/3, queue: extra wait/25ms, fast: arrivals in 1s/8, slow: arrivals in 2s/12, spread: extra exposed users"),
'cache':dict(
basis="eviction priority for a resident. age: time since last hit/64, uses: its hits or references in last 64/8, cost: its miss cost/12, recent: its references in last 8/4, price: incoming cost/12, demand: incoming count in last 64/8, fill: age since insertion/64, burst: recent miss fraction",
guard="veto for incoming item. gap: time since last request for it/64, seen: references to it in last 64/8, value: miss cost/12, hits: recent system hit fraction, fast: references to it in last 8/4, slow: fraction of distinct items in last 64, load: recent system miss fraction")}
def parse(domain,role,line):
    return compile_line(line,role,NAMES_BY_TASK[domain][role])

def gpu_router(policy):
    rank,alarm=(parse('gpu',role,line) for role,line in zip(('basis','guard'),policy))
    last1,last2=deque(),deque()
    def route(cards,t,L,g,i,thr):
        for q,dt in ((last1,1000),(last2,2000)):
            while q and q[0]<=t-dt:q.popleft()
            q.append(t)
        loads=[x.load for x in cards]
        m=min(loads)
        ref=loads.index(m)
        if m>2 or len(last2)>11 or max(loads)>=16:return ref
        def exposed(d):
            gap=prefill(L)+decode(d.load+1,d.kv+L+1)
            return sum(k for k,h in zip(d.counts,thr) if gap>h)
        default=cards[ref]
        z0=exposed(default)
        level=sum(loads)/16.
        best=-float('inf')
        target=ref
        for j,d in enumerate(cards):
            if not d.load or d.queue or j==ref or d.load-m>8:continue
            delay=max(0.,d.now-max(t,default.now))/25.
            if delay>1.:continue
            risk=max(0,exposed(d)-z0)
            if risk>1 or (risk and d.load-m>3):continue
            if alarm((level,d.load/8,m/3,delay,len(last1)/8,len(last2)/12,risk))>=.5:continue
            life=(d.running[-1][0]-d.tick)/127 if d.running else 0.
            score=rank((int(m==0),d.load/8,m/3,life,L/1024,risk,delay,level))
            if score>best:
                target,best=j,score
        return target
    return route

def signature(actions):
    return hashlib.sha256(bytes(actions)).hexdigest()[:24]
def dispatch(pol,sc,seed):
    actions=[]
    if pol=='base':
        f=None
    elif isinstance(pol,dict):
        from .congestion import blocks
        f=blocks(pol)
    else:f=gpu_router(pol)
    x=simulate(BASE,sc,seed,router=f,audit=actions)
    assert x['n']==x['completed']==len(actions)
    return x['e'],(x['tt'],*x['risk']),x['n'],signature(a[4] for a in actions)

@lru_cache(512)
def stream(sc,seed):
    # 96 objects of equal size. Penalty is known at request time, not used by the generator.
    rng=random.Random(7400000+seed)
    keys=list(range(96))
    rng.shuffle(keys)
    prices=[rng.choice((1,1,1,4,4,12)) for _ in keys]
    trace=[]
    for i in range(384):
        u=rng.random()
        # All scenes share the request universe; the workload changes its locality.
        a,b=rng.randrange(96),int(rng.random()**2*18)
        if sc=='hot':j=b if u<.85 else a
        elif sc=='scan':j=20+(i%76) if i%96>=68 else b
        elif sc=='switch':j=20*(i//128)+b if u<.9 else a
        elif sc=='mixed':j=a if u<.28 else b+(i//96)*8
        elif sc=='drift':j=(b+4*(i//24))%96 if u<.90 else a
        elif sc=='longscan':j=20+(i%76) if i%128>=60 else b
        else:raise ValueError(sc)
        trace.append(keys[j])
    return tuple(trace),tuple(prices)

def cache(pol,sc,seed,ledger=None):
    if pol=='base':pol=START['cache']
    rank,alarm=(parse('cache',role,line) for role,line in zip(('basis','guard'),pol))
    trace,cost=stream(sc,seed)
    recent,history,last=[0]*96,[0]*96,[-999]*96
    slots={};past=deque(maxlen=16);penalty=miss=distinct=0
    choices=[]
    for i,k in enumerate(trace):
        hit=k in slots
        restrict=False
        if ledger is not None:
            restrict=ledger(k,hit,i)
        if hit:choices.append(96) # hit
        else:
            miss+=1
            penalty+=cost[k]
            if len(slots)<12:
                choices.append(97);slots[k]=i
            elif restrict:
                victim=min(slots,key=last.__getitem__)
                choices.append(victim)
                del slots[victim];slots[k]=i
            else:
                freq=sum(past)/len(past)
                skip=alarm((min(1,(i-last[k])/64),history[k]/8,cost[k]/12,
                            1-freq,recent[k]/4,distinct/min(i,64),freq))
                if skip>=.5:choices.append(98)
                else:
                    def priority(a):
                        return rank(((i-last[a])/64,history[a]/8,cost[a]/12,recent[a]/4,
                             cost[k]/12,history[k]/8,(i-slots[a])/64,freq))
                    victim=max(slots,key=priority)
                    choices.append(victim)
                    del slots[victim];slots[k]=i
        past.append(int(not hit))
        if i>=8:recent[trace[i-8]]-=1
        if i>=64:
            old=trace[i-64];history[old]-=1
            if not history[old]:distinct-=1
        if not history[k]:distinct+=1
        last[k]=i
        recent[k]+=1
        history[k]+=1
    return penalty/len(trace),(miss/len(trace),),len(trace),signature(choices)

@lru_cache(8192)
def baseline(task,sc,s):
    return (dispatch if task=='gpu' else cache)('base',sc,s)

def evaluate(task,policy,scene,seed):
    ref=baseline(task,scene,seed)
    cur=ref if policy=='base' else (dispatch if task=='gpu' else cache)(policy,scene,seed)
    assert ref[2]==cur[2]
    tol=(50.,.005,.005,.005,.005) if task=='gpu' else (.01,)
    return dict(scene=scene,seed=seed,n=cur[2],cost=cur[0],raw=cur[1],
                limits=[(a-b)/t for a,b,t in zip(cur[1],ref[1],tol)],behavior=cur[3])

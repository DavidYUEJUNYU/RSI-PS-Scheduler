"""Paired action labels, using the state at a decision boundary only."""
from collections import deque
from math import inf
import random
from .sim import Device, BASE, FIXED, SCENES, THR, CAP, NOUT, decode, prefill, route, simulate

FIELDS = ('idle','fill','floor','life','size','late','wait','pressure')
TARGETS = ('gain','delay','harm')
SPLIT = {'fit':(21,22,23),'probe':(31,32),'audit':(41,42)}
# Labels are normalized J, ms and counts. No future arrivals in either branch.
SCALE = (600.,50.,4.)

def alternatives(cards,t,L,g,i,thr):
    j0 = min(range(len(cards)),key=lambda j:(cards[j].load,j))
    ref = cards[j0]
    level = sum(c.load for c in cards)/64
    for j,c in enumerate(cards):
        n = c.load
        if j==j0 or not n or n>=CAP or c.queue:
            continue
        span = (c.running[-1][0]-c.tick)/(NOUT-1) if c.running else 0.
        gap = prefill(L)+decode(n+1,c.kv+L+1)
        at_risk = sum(k for k,h in zip(c.counts,thr) if gap>h)
        wait = max(0.,c.now-max(t,ref.now))/50
        yield j0,j,(int(ref.load==0),n/16,ref.load/16,span,L/1024,at_risk/4,wait,level)

def clone(c):
    d=Device()
    d.__dict__.update(vars(c))
    d.queue,d.running=deque(c.queue),deque(c.running)
    d.inflight,d.counts=c.inflight.copy(),c.counts.copy()
    return d

def finish(c,job=None):
    d=clone(c)
    if job is not None:
        d.queue.append(job)
        d.load+=1
    s=([],[],[0,None,None,[]],[])
    d.advance(inf,s)
    assert not d.load
    missed=[0]*4
    for dt,a,b,c1,e in s[1]:
        if dt>THR[0]:
            missed[0]+=a
            if dt>THR[1]:
                missed[1]+=b
                if dt>THR[2]:
                    missed[2]+=c1
                    if dt>THR[3]:
                        missed[3]+=e
    return d.extra-c.extra,(s[0][-1] if job else 0.),missed

def branch(a,b,job):
    # Change the target of exactly one new job, then drain both affected cards.
    u,v=finish(a,job),finish(b)
    w,z=finish(a),finish(b,job)
    saved=(u[0]+v[0])-(w[0]+z[0])
    delay=z[1]-u[1]
    deltas=[w[2][k]+z[2][k]-u[2][k]-v[2][k] for k in range(4)]
    return saved,delay,deltas

def collect(split):
    rows=[]
    for sid,scene in enumerate(SCENES[:4]):
        for seed in SPLIT[split]:
            for p,mode in enumerate((BASE,FIXED)):
                rng=random.Random(731000+1000*sid+10*seed+p)
                samples=[]
                count=0
                def choose(cards,t,L,g,i,thr):
                    nonlocal count
                    opts=list(alternatives(cards,t,L,g,i,thr))
                    if opts:
                        count+=1
                        k=len(samples) if len(samples)<80 else rng.randrange(count)
                        if k<80:
                            a,b,x=rng.choice(opts)
                            snapshot=(clone(cards[a]),clone(cards[b]),(t,L,g,i),a,b,x)
                            if k==len(samples):samples.append(snapshot)
                            else:samples[k]=snapshot
                    return route(cards,L,mode,i,thr)
                simulate(BASE,scene,seed,router=choose)
                for left,right,job,a,b,x in sorted(samples,key=lambda u:u[2][3]):
                    save,delay,d=branch(left,right,job)
                    row=dict(scene=scene,seed=seed,behavior=p,request=job[3],arrival=job[0],
                             prompt=job[1],group=job[2]+1,reference=a,alternate=b,
                             **dict(zip(FIELDS,x)),**dict(zip(('d1','d2','d3','d4'),d)))
                    row.update(saved_J=save,extra_ms=delay,gain=save/SCALE[0],
                               delay=max(0.,delay)/SCALE[1],harm=sum(max(0,v) for v in d)/SCALE[2])
                    rows.append(row)
    return rows

"""Deterministic, event-driven four-replica micro-simulator. Times in ms."""
import csv
import json
import math
import random
from collections import deque
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CAL = json.loads((DATA / 'calibration.json').read_text())
with (DATA / 'perception.csv').open() as f:
    PS = list(csv.DictReader(f))
with (DATA / 'profile.csv').open() as f:
    PROFILE = list(csv.DictReader(f))
W = {(int(x['concurrency']), int(x['prompt_len'])): float(x['mean_power_w']) for x in PROFILE}
IDLE = CAL['idle_w']
D = CAL['decode']
P = CAL['prefill']
NOUT = 128
CAP = 16
SCENES = ['low', 'mid', 'high', 'burst', 'shift']
SEEDS = dict(dev=range(3), val=range(10,13), test=range(100,110))
def limits(c=CAL['char_rate'], key='jnd_ms'):
    return tuple(c*(float(x['ref_tbt_ms'])+float(x[key])) for x in PS)
THR = limits()
ALT = dict(main=THR, slowchar=limits(CAL['char_p10_med_p90'][0]),
           fastchar=limits(CAL['char_p10_med_p90'][2]), order=limits(key='jnd_order_controlled_ms'),
           lower=limits(key='jnd_ci_lo'), upper=limits(key='jnd_ci_hi'))
def prefill(n):
    return P['a_ms_per_tok']*n+P['b_ms']
def decode(b, s):
    return D['a_ms_per_req']*b+D['b_ms_per_kv_tok']*s+D['c_ms']

@lru_cache(None)
def power(b, total_prompt):
    if not b:
        return IDLE
    assert 1 <= b <= 16 and 256*b <= total_prompt <= 1024*b
    length = total_prompt/b
    l, h = (256,512) if length <= 512 else (512,1024)
    def linear(j):
        return W[j,l]+(length-l)*(W[j,h]-W[j,l])/(h-l)
    for a,z in [(1,2),(2,4),(4,8),(8,12),(12,16)]:
        if a<=b<=z:
            return linear(a)+(b-a)*(linear(z)-linear(a))/(z-a)

@lru_cache(None)
def arrivals(scene, seed, seconds=60):
    """Shared arrival/length stream for mid and shift. Only group cutoffs change."""
    rnd = random.Random(100000*SCENES.index('mid' if scene=='shift' else 'burst' if scene=='flash' else scene)+seed)
    seq = []
    if scene=='flash':
        blocks=[(0,22,4),(22,38,24),(38,60,4)]
    else:
        blocks = [(0,20,4),(20,40,20),(40,60,4)] if scene=='burst' else [(0,60,dict(low=2,mid=8,high=12,shift=8)[scene])]
    for start,stop,rate in blocks:
        t = start
        while True:
            t += rnd.expovariate(rate)
            if t >= min(stop,seconds):
                break
            x = rnd.random()
            y = rnd.random()
            g = int(y*4) if scene!='shift' else (0 if y<.6 else min(3,1+int((y-.6)*7.5)))
            seq.append((t*1000,256 if x<.5 else (512 if x<.8 else 1024),g))
    return tuple(seq)

# One bounded condition followed by a rank operation and a least-load fallback.
GRID = dict(cap=[1,2,3,4,6,8,12,16], length=[256,512,1024],
            risk=[0,25,50,75,100], rank=['pack','safe','short'],
            focus=['energy','risk','delay'])
BASE = dict(cap=1,length=1024,risk=0,rank='pack',focus='energy')
FIXED = dict(cap=16,length=1024,risk=0,rank='pack',focus='risk')
def legal(p):
    return (isinstance(p,dict) and set(p)==set(GRID) and
            all(type(p[k]) is type(opts[0]) and p[k] in opts for k,opts in GRID.items()))
def route(cards, length, policy, idx, thresholds):
    if policy == 'rr':
        return idx%len(cards)
    base = min(range(len(cards)),key=lambda j: (cards[j].load,j))
    if length>policy['length'] or policy['cap']==1:
        return base
    choices = []
    for j,c in enumerate(cards):
        b = len(c.running)+len(c.inflight)
        if not b or c.queue or b>=policy['cap']:
            continue
        dt = prefill(length)+decode(b+1,c.kv+length+1)
        n = sum(x for x,limit in zip(c.counts,thresholds) if dt>limit)
        if 100*n > policy['risk']*b:
            continue
        key = {'pack':(-b,n/b,j),'safe':(n/b,-b,j),'short':(c.kv/b,-b,j)}[policy['rank']]
        choices.append((key,j))
    return min(choices)[1] if choices else base

class Device:
    """State at the next scheduling boundary. In-flight batches complete atomically."""
    def __init__(self):
        self.queue = deque()
        self.running = deque()  # (completion_tick, prompt_length, group, request_id)
        self.now = self.extra = self.busy = self.wait = 0.
        self.counts = [0]*4
        self.tick = self.kv = self.prompt = self.load = 0
        self.recent = None
        self.completed = 0
        self.inflight = []
    def advance(self, until, storage):
        # Execute only at a boundary, allowing at most one prefill before a decode.
        delays, gaps, worst, events = storage
        while self.now<=until and (self.queue or self.running or self.inflight):
            if self.inflight:
                # Remove requests whose last token has just been delivered.
                for length,g in self.inflight:
                    self.counts[g]-=1
                    self.prompt-=length
                    self.kv-=length+NOUT
                    self.completed+=1
                    self.load-=1
                self.inflight.clear()
                if not self.running and not self.queue:
                    break
            if self.queue and self.recent is None and len(self.running)<CAP:
                t,length,g,i=self.queue.popleft()
                self.now=max(t,self.now)
                dt=prefill(length)
                self.prompt+=length
                self.kv+=length+1
                self.running.append((self.tick+NOUT-1,length,g,i))
                self.counts[g]+=1
                self.recent=(g,dt,i)
                delays.append(self.now+dt-t)
                if getattr(self,'arrival_delay',None) is not None:
                    self.arrival_delay[i]=self.now+dt-t
            else:
                dt=decode(len(self.running),self.kv)
                self.tick+=1
                self.kv+=len(self.running)
                if self.recent is None:
                    gaps.append((dt,*self.counts))
                else:
                    g,p,i=self.recent
                    others=self.counts.copy()
                    others[g]-=1
                    gaps.append((dt, *[int(k==g) for k in range(4)]))
                    if len(self.running)>1:
                        gap=dt+p
                        gaps.append((gap,*others))
                        if gap>worst[0]:
                            worst[:] = [gap, i, round(self.now,3),others]
                    self.recent=None
                while self.running and self.running[0][0]==self.tick:
                    _,length,g,i=self.running.popleft()
                    self.inflight.append((length,g))
            b=len(self.running)+len(self.inflight)
            self.extra += (power(b,self.prompt)-IDLE)*dt/1000
            self.busy += dt
            self.now+=dt

def simulate(policy, scene, seed, uniform=False, seconds=60, audit=None, router=None, arrival_delay=None):
    """No reference to future arrivals or future lengths in the routing decision."""
    if policy!='rr' and not legal(policy):
        raise ValueError('illegal policy')
    cards=[Device() for _ in range(4)]
    if arrival_delay is not None:
        for c in cards:c.arrival_delay=arrival_delay
    thr=(sum(THR)/4,)*4 if uniform else THR
    delays,gaps,worst,events=storage=([],[],[0,None,None,[]],[])
    arr=arrivals(scene,seed,seconds)
    destination=[0]*4
    for i,(t,L,g) in enumerate(arr):
        for c in cards:
            c.advance(t,storage)
        j=route(cards,L,policy,i,thr) if router is None else router(cards,t,L,g,i,thr)
        if not isinstance(j,int) or not 0<=j<len(cards):
            raise ValueError('invalid destination')
        c=cards[j]
        if audit is not None:
            audit.append([i,round(t,5),L,g+1,j,*(k.load for k in cards)])
        c.queue.append((t,L,g,i))
        c.load+=1
        destination[j]+=1
    for c in cards:
        c.advance(math.inf,storage)
    n=len(arr)
    assert sum(c.completed for c in cards)==len(delays)==n and n
    wall=max(seconds*1000,max(c.now for c in cards))
    energy=len(cards)*IDLE*wall/1000+sum(c.extra for c in cards)
    a=np.asarray(gaps)
    values=a[:,0]
    count=a[:,1:]
    size=count.sum(0)
    assert size.sum()==n*(NOUT-1)
    risks={name:[float(col[values>limit].sum()/max(1,total)) for limit,col,total in zip(limits_,count.T,size)] for name,limits_ in ALT.items()}
    # Exact linear percentiles on the multiset of emitted intervals.
    quant=np.percentile(np.repeat(values,count.sum(1).astype(int)),[50,95,99])
    return dict(n=n,completed=n,seconds=wall/1000,energy=energy,e=energy*1000/(n*NOUT),
                throughput=n*NOUT*1000/wall,tt=float(np.percentile(delays,95)),
                tt50=float(np.percentile(delays,50)),p50=float(quant[0]),p95=float(quant[1]),p99=float(quant[2]),
                risk=risks['main'],alt=risks,busy=sum(c.busy for c in cards)/wall,
                peak=worst,groups=(size/(NOUT-1)).astype(int).tolist(),sent=destination)
